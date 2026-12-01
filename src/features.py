"""Shared code: loading events, building labelled snapshots and per-user features.

Main idea
---------
For a cutoff date c:
  * features are computed ONLY from events strictly before c
  * label = 1 if the user reaches "Cancellation Confirmation" in [c, c + 10 days)
  * only users who are still customers at c (active before c, not churned before c) are kept

Train: several fake cutoffs inside the observation period (each one gives a labelled snapshot).
Test: cutoff = 2018-11-20, no label.

All activity features use FIXED windows (last 3 / 7 / 14 days) so they mean the same thing at every
cutoff, whether the user has 16 or 50 days of history.
"""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

CHURN_PAGE = "Cancellation Confirmation"
ANON_ID = "1261737"  # placeholder id collecting all Logged Out / Guest events in test
TEST_CUTOFF = pd.Timestamp("2018-11-20")
HORIZON_DAYS = 10
MAX_WINDOW = 14  # longest feature window (days)

COLUMNS = ["userId", "time", "page", "sessionId", "level", "length",
           "song", "artist", "registration", "gender", "userAgent"]

# pages we count in the last 14 days, with their feature name
# (NextSong is counted separately as `songs_*`; Cancel / Cancellation Confirmation are the churn itself -> never features)
PAGES = {
    "Thumbs Up": "thumbs_up",
    "Thumbs Down": "thumbs_down",
    "Add to Playlist": "add_playlist",
    "Add Friend": "add_friend",
    "Roll Advert": "ads",
    "Downgrade": "downgrade_page",
    "Submit Downgrade": "submit_downgrade",
    "Upgrade": "upgrade_page",
    "Submit Upgrade": "submit_upgrade",
    "Help": "help",
    "Error": "errors",
    "Settings": "settings",
    "Save Settings": "save_settings",
    "Logout": "logout",
    "Home": "home",
    "About": "about",
}


# ----------------------------------------------------------------------------- loading
def load_events(path, drop_anon=True):
    """Read a parquet file with only the useful columns (text columns as category to save memory).

    Rows are sorted by user and time: `build_features` relies on this order.
    """
    df = pq.read_table(path, columns=COLUMNS).to_pandas(strings_to_categorical=True)
    df["userId"] = df["userId"].astype(str)
    if drop_anon:
        df = df[df["userId"] != ANON_ID]
    return df.sort_values(["userId", "time"], kind="stable").reset_index(drop=True)


# ----------------------------------------------------------------------------- labels
def churn_times(events):
    """Time of the cancellation for every user who churned."""
    return events.loc[events["page"] == CHURN_PAGE].groupby("userId")["time"].min()


def make_labels(events, cutoff, horizon_days=HORIZON_DAYS, churn=None):
    """Users still customers at `cutoff` + label (churn within the next `horizon_days`)."""
    cutoff = pd.Timestamp(cutoff)
    if churn is None:
        churn = churn_times(events)
    users = pd.Index(events.loc[events["time"] < cutoff, "userId"].unique(), name="userId")
    ct = churn.reindex(users)                        # churn time, NaT if the user never churned
    ct = ct[~(ct < cutoff)]                          # drop users who already churned
    end = cutoff + pd.Timedelta(days=horizon_days)
    return ((ct >= cutoff) & (ct < end)).astype(int).rename("label")


# ----------------------------------------------------------------------------- features
def _window(events, cutoff, days):
    """Events in the `days` days just before `cutoff`."""
    start = cutoff - pd.Timedelta(days=days)
    return events[(events["time"] >= start) & (events["time"] < cutoff)]


def _activity(win, days):
    """Volume features for one window."""
    g = win.groupby("userId")
    return pd.DataFrame({
        f"events_{days}d": g.size(),
        f"songs_{days}d": g["song"].count(),
        f"sessions_{days}d": g["sessionId"].nunique(),
        f"active_days_{days}d": win["time"].dt.floor("D").groupby(win["userId"]).nunique(),
        f"listen_hours_{days}d": g["length"].sum() / 3600,
    })


def build_features(events, cutoff, users=None):
    """One row per user, computed only from events strictly before `cutoff`."""
    cutoff = pd.Timestamp(cutoff)
    past = events[events["time"] < cutoff]           # <- the only data we are allowed to see
    if users is None:
        users = pd.Index(past["userId"].unique(), name="userId")
    feats = pd.DataFrame(index=users)

    # --- static user info (from all past events) -------------------------------------
    g_all = past.groupby("userId")
    last = g_all.tail(1).set_index("userId")         # each user's last event (events are sorted by time)
    feats["account_age_days"] = (cutoff - g_all["registration"].first()).dt.total_seconds() / 86400
    feats["is_male"] = (g_all["gender"].first().astype(str) == "M").astype(int)
    # level at the cutoff (a Submit row still shows the old level -> correct it)
    level = last["level"].astype(str)
    level[last["page"] == "Submit Downgrade"] = "free"
    level[last["page"] == "Submit Upgrade"] = "paid"
    feats["is_paid"] = (level == "paid").astype(int)
    ua = g_all["userAgent"].first().astype(str)
    feats["os_windows"] = ua.str.contains("Windows").astype(int)
    feats["os_mac"] = ua.str.contains("Macintosh").astype(int)
    feats["os_mobile"] = ua.str.contains("iPhone|iPad|Android").astype(int)

    # --- recency (capped so train and test are comparable) ----------------------------
    days_since = (cutoff - g_all["time"].max()).dt.total_seconds() / 86400
    feats["days_since_last"] = days_since.clip(upper=MAX_WINDOW)

    # --- activity volume in fixed windows ---------------------------------------------
    for d in (3, 7, 14):
        feats = feats.join(_activity(_window(past, cutoff, d), d))

    # --- trend: last 7 days vs the 7 days before ----------------------------------------
    prev = _window(past, cutoff - pd.Timedelta(days=7), 7)   # days 14 -> 7 before the cutoff
    feats = feats.join(prev.groupby("userId")["song"].count().rename("songs_prev7d"))
    feats = feats.fillna(0)
    feats["songs_trend"] = np.log1p(feats["songs_7d"]) - np.log1p(feats["songs_prev7d"])

    # --- behaviour in the last 14 days -------------------------------------------------
    w14 = _window(past, cutoff, MAX_WINDOW)
    # one column per page: how many times the user visited it (0 if never)
    counts = (w14[w14["page"].isin(PAGES.keys())]
              .groupby(["userId", "page"], observed=True).size()
              .unstack(fill_value=0))
    counts.columns = counts.columns.astype(str)
    counts = counts.reindex(columns=list(PAGES), fill_value=0)
    counts.columns = [f"{PAGES[p]}_14d" for p in counts.columns]
    feats = feats.join(counts).fillna(0)

    # rates
    # - per song: divide by (songs + 1). The +1 smooths users with very few songs (e.g. 1 song + 1 ad would give
    #   ads_per_song = 1.0, an extreme value that is mostly noise). Tested: "+1" CV AUC 0.7263 vs "min 1" 0.7225.
    # - per session: divide by the real number of sessions (min 1). Sessions are often only 1-3, so "+1" would
    #   distort a lot (1 session of 40 songs -> 20 songs/session).
    songs = feats["songs_14d"]
    per_session = feats["sessions_14d"].clip(lower=1)
    feats["thumbs_up_per_song"] = feats["thumbs_up_14d"] / (songs + 1)
    feats["thumbs_down_per_song"] = feats["thumbs_down_14d"] / (songs + 1)
    feats["ads_per_song"] = feats["ads_14d"] / (songs + 1)
    # share of likes among all thumbs; the +1 / +2 gives 0.5 (neutral) when the user gave no thumbs at all
    feats["like_ratio"] = (feats["thumbs_up_14d"] + 1) / (feats["thumbs_up_14d"] + feats["thumbs_down_14d"] + 2)
    feats["errors_per_session"] = feats["errors_14d"] / per_session
    feats["songs_per_session"] = songs / per_session

    # session duration (minutes) in the last 14 days
    s = w14.groupby(["userId", "sessionId"])["time"].agg(["min", "max"])
    dur = ((s["max"] - s["min"]).dt.total_seconds() / 60).groupby("userId").mean()
    feats = feats.join(dur.rename("session_minutes_14d")).fillna({"session_minutes_14d": 0})

    # --- music taste / diversity in the last 14 days -----------------------------------
    w_songs = w14[w14["page"] == "NextSong"]
    feats = feats.join(pd.DataFrame({
        # a song = (artist, title): different songs can share a title
        "distinct_songs_14d": w_songs.drop_duplicates(["userId", "artist", "song"]).groupby("userId").size(),
        "distinct_artists_14d": w_songs.groupby("userId")["artist"].nunique(),
    })).fillna(0)
    feats["song_diversity"] = feats["distinct_songs_14d"] / (songs + 1)
    feats["artist_diversity"] = feats["distinct_artists_14d"] / (songs + 1)

    return feats.astype(float)


# ----------------------------------------------------------------------------- datasets
def default_cutoffs(last="2018-11-10", n=7, every_days=4):
    """n cutoffs, `every_days` apart, the latest one being `last` (latest possible with a 10-day label)."""
    last = pd.Timestamp(last)
    return [last - pd.Timedelta(days=every_days * i) for i in reversed(range(n))]


def build_train_set(events, cutoffs):
    """Stack labelled snapshots: one row per (user, cutoff)."""
    churn = churn_times(events)
    parts = []
    for c in cutoffs:
        y = make_labels(events, c, churn=churn)
        X = build_features(events, c, users=y.index)
        X["label"] = y
        X["cutoff"] = pd.Timestamp(c)
        parts.append(X.reset_index())
    return pd.concat(parts, ignore_index=True)


def build_test_set(events, cutoff=TEST_CUTOFF):
    """Features of every test user at the real cutoff (no label)."""
    X = build_features(events, cutoff)
    X["cutoff"] = pd.Timestamp(cutoff)
    return X.reset_index()
