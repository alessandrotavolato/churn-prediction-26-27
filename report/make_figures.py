"""Figures for the report. Run from the repo root: python report/make_figures.py [names...]
Every number comes from the data, results/ or the same code as the notebooks."""
import sys, json
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

BLUE, ORANGE, RED, GREY, INK, INK2 = "#257de0", "#f47230", "#ec4647", "#b5b5b5", "#191919", "#666666"
plt.rcParams.update({
    "font.family": "Helvetica Neue", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": "#cccccc", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})
OUT = "report/figures/"
_train = None

def train():
    global _train
    if _train is None:
        _train = pd.read_parquet("train.parquet", columns=["userId", "time", "page", "level"])
        _train["userId"] = _train["userId"].astype(str)
        _train = _train.sort_values(["userId", "time"], kind="stable").reset_index(drop=True)
    return _train

def save(fig, name):
    fig.savefig(OUT + name + ".png")
    plt.close(fig)
    print("saved", name)

# ---------------------------------------------------------------- EDA
def churn_per_day():
    t = train()
    churn = t.loc[t["page"] == "Cancellation Confirmation"].groupby("userId")["time"].min()
    per_day = churn.dt.floor("D").value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    ax.plot(per_day.index, per_day.values, color=BLUE, lw=1.6, marker="o", ms=2.5)
    ax.set_ylim(0, None)
    ax.set_ylabel("users cancelling")
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    save(fig, "churn_per_day")

def page_ratio():
    t = train()
    churners = set(t.loc[t["page"] == "Cancellation Confirmation", "userId"])
    share = pd.crosstab(t["userId"], t["page"], normalize="index").drop(columns=["Cancel", "Cancellation Confirmation"])
    is_ch = share.index.isin(churners)
    ratio = (share[is_ch].mean() / share[~is_ch].mean()).sort_values()
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    colors = [BLUE if v > 1.1 else GREY for v in ratio.values]
    ax.barh(ratio.index, ratio.values - 1, left=1, color=colors, height=0.7)
    ax.axvline(1, color=INK2, lw=0.8)
    ax.set_xlim(0.75, 1.65)
    ax.set_xlabel("share of a page in churners' activity ÷ in stayers'")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    save(fig, "page_ratio")
    return ratio

# ---------------------------------------------------------------- dataset
def snapshot_timeline():
    from src.features import default_cutoffs
    cuts = default_cutoffs(n=13, every_days=2)
    start, test = pd.Timestamp("2018-10-01"), pd.Timestamp("2018-11-20")
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    rows = [0, 6, 12]                      # show 3 of the 13 cutoffs in full
    for k, i in enumerate(rows):
        c = cuts[i]; y = 2 - k
        ax.barh(y, (c - start).days, left=start, height=0.5, color="#cfe2f8")
        ax.barh(y, 14, left=c - pd.Timedelta(days=14), height=0.5, color=BLUE)
        ax.barh(y, 10, left=c, height=0.5, color=ORANGE)
        ax.text(c, y + 0.36, f"cutoff {c:%d %b}", ha="center", fontsize=7.5, color=INK)
    y = -1.1
    ax.barh(y, (test - start).days, left=start, height=0.5, color="#cfe2f8")
    ax.barh(y, 14, left=test - pd.Timedelta(days=14), height=0.5, color=BLUE)
    ax.barh(y, 10, left=test, height=0.5, color="none", edgecolor=ORANGE, hatch="///", lw=0.8)
    ax.text(test, y + 0.36, "test cutoff 20 Nov", ha="center", fontsize=7.5, color=INK)
    for c in cuts:
        ax.plot([c, c], [-0.45, -0.2], color=INK2, lw=0.8)
    ax.text(cuts[0] - pd.Timedelta(days=0.6), -0.33, "13 cutoffs, every 2 days:", ha="right", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks([2, 1, 0, -1.1], ["training row", "training row", "training row", "test row"])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-1.6, 2.65)
    ax.set_xlim(start, pd.Timestamp("2018-12-01"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#cfe2f8", label="whole history (features)"), Patch(color=BLUE, label="last 14 days (features)"),
                       Patch(color=ORANGE, label="next 10 days (label: cancels?)"),
                       Patch(facecolor="none", edgecolor=ORANGE, hatch="///", label="unknown: what Kaggle scores")],
              loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, fontsize=7.5, handlelength=1.4)
    save(fig, "snapshot_timeline")

# ---------------------------------------------------------------- models
def model_heatmap():
    d = pd.read_csv("results/04_feature_sets.csv")
    m = d.groupby(["model", "feature_set"])["auc"].max().unstack()[["all", "14d only", "no rates", "top 20"]]
    m = m.loc[m["all"].sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    im = ax.imshow(m.values, cmap="Blues", vmin=0.68, vmax=0.74, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.722 else INK)
    ax.set_xticks(range(4), m.columns); ax.set_yticks(range(len(m)), m.index)
    ax.tick_params(length=0); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    ax.xaxis.tick_top()
    save(fig, "model_heatmap")

# ---------------------------------------------------------------- features
def cancel_chance():
    t = train()
    nxt = t.groupby("userId")["page"].shift(-1)
    ch = (nxt == "Cancel").groupby([t["page"].astype(str), t["level"].astype(str)]).mean()
    ch = ch[ch > 0].sort_values()
    labels = [f"{p} ({l})" for p, l in ch.index]
    fig, ax = plt.subplots(figsize=(4.4, 2.5))
    ax.barh(labels, ch.values * 100, color=BLUE, height=0.65)
    for y, v in enumerate(ch.values * 100):
        ax.text(v + 0.03, y, f"{v:.2f}%", va="center", fontsize=7.5, color=INK)
    ax.set_xlim(0, 2.5)
    ax.set_xlabel("% of visits immediately followed by Cancel")
    ax.tick_params(axis="y", length=0); ax.grid(axis="y", visible=False)
    save(fig, "cancel_chance")
    return ch


# ---------------------------------------------------------------- final model
def final_comparison():
    d = pd.read_csv("results/06_final_comparison.csv")
    col = "bal_acc (honest threshold)"
    order = d.groupby("model")[col].mean().sort_values()
    final = json.load(open("results/06_final_choice.json"))["final_model"]
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    for j, m in enumerate(order.index):
        v = d.loc[d["model"] == m, col]
        ax.scatter(v, [j] * len(v), s=12, color=GREY, zorder=2)
        ax.scatter(v.mean(), j, s=55, color=RED if m == final else BLUE, zorder=3, edgecolor="white", lw=1)
        ax.text(0.6995, j, f"{v.mean():.4f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(order)), order.index); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.6875, 0.7012)
    ax.set_xlabel("balanced accuracy, honest threshold (small dots: 5 CV splits, large: mean)")
    ax.grid(axis="y", visible=False)
    save(fig, "final_comparison")

def final_scores():
    """Same code as notebook 07, section 2: out-of-fold scores of the final model on the dev set."""
    from lightgbm import LGBMClassifier
    from sklearn.model_selection import StratifiedGroupKFold
    from src.modeling import split_holdout, best_threshold
    final = pd.read_parquet("data/train_features_final.parquet")
    feats = pd.read_csv("results/05_final_features.csv")["feature"].tolist()
    params = json.load(open("results/06_final_choice.json"))["params"]
    dev, _ = split_holdout(final)
    y = dev["label"].values
    oof = np.zeros(len(dev))
    for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(dev, y, dev["userId"]):
        m = LGBMClassifier(**params, subsample_freq=1, random_state=0, n_jobs=-1, verbose=-1)
        oof[va] = m.fit(dev[feats].iloc[tr], y[tr]).predict_proba(dev[feats].iloc[va])[:, 1]
    thr, ba = best_threshold(y, oof)
    bins = np.logspace(np.log10(oof.min()), np.log10(oof.max()), 55)
    fig, ax = plt.subplots(figsize=(5.0, 2.5))
    ax.hist(oof[y == 0], bins=bins, density=True, alpha=0.55, color=ORANGE, label="stayed")
    ax.hist(oof[y == 1], bins=bins, density=True, alpha=0.55, color=BLUE, label="churned")
    ax.axvline(thr, color=INK, lw=1, ls="--")
    ax.text(thr * 1.08, ax.get_ylim()[1] * 0.92, f"threshold {thr:.3f}", fontsize=7.5, color=INK)
    ax.set_xscale("log"); ax.set_yticks([])
    ax.set_xlabel("predicted churn probability (out-of-fold, log scale)")
    ax.legend(loc="upper left", fontsize=7.5)
    save(fig, "final_scores")
    print(f"thr {thr:.4f} ba {ba:.4f} caught {(oof[y==1]>=thr).mean():.3f} stayers {(oof[y==0]<thr).mean():.3f}")

def importance():
    imp = pd.read_csv("results/07_permutation_importance.csv", index_col=0)
    top = imp.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    ax.barh(top.index, top["AUC drop"] * 1000, xerr=top["std over folds"] * 1000, color=BLUE, height=0.65,
            error_kw=dict(ecolor=INK2, lw=0.8))
    ax.set_xlabel("AUC drop when the feature is shuffled (×1000)")
    ax.tick_params(axis="y", length=0); ax.grid(axis="y", visible=False)
    save(fig, "importance")

ALL = [churn_per_day, page_ratio, snapshot_timeline, model_heatmap, cancel_chance, final_comparison, final_scores, importance]
if __name__ == "__main__":
    names = sys.argv[1:]
    for f in ALL:
        if not names or f.__name__ in names:
            r = f()
            if r is not None: print(r.round(4))
