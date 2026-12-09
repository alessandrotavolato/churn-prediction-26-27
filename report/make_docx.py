"""Builds report/report_generated.docx (the base for the hand-edited Churn_Prediction_Report_draft_v1.docx, which it never overwrites). Run from the repo root after make_figures.py: python report/make_docx.py
Needs python-docx (pip install python-docx). Inline markup in the text: **bold**, *italic*, `code`."""
import re
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

FIG = "report/figures/"
BLUE, GREY, INK = RGBColor(0x25, 0x7D, 0xE0), RGBColor(0x55, 0x55, 0x55), RGBColor(0x19, 0x19, 0x19)
FONT, MONO = "Times New Roman", "Times New Roman"
AUTHORS = "Rita Najeddine, Alessandro Tavolato"

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2)
sec.top_margin, sec.bottom_margin = Cm(2.6), Cm(1.8)
WIDTH = Cm(17)

st = doc.styles["Normal"]
st.font.name, st.font.size, st.font.color.rgb = FONT, Pt(11), INK
st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
for sty in ("List Bullet",):
    doc.styles[sty].font.name = FONT
st.paragraph_format.space_after = Pt(6)
st.paragraph_format.line_spacing = 1.0
st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY      # text straight on both sides
for name, size, before in [("Title", 20, 0), ("Heading 1", 14, 9), ("Heading 2", 11.5, 6)]:
    s = doc.styles[name]
    s.font.name, s.font.size, s.font.bold, s.font.color.rgb = FONT, Pt(size), True, INK
    s.element.rPr.rFonts.set(qn("w:asciiTheme"), "") if False else None
    rf = s.element.rPr.find(qn("w:rFonts"))
    if rf is not None:
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            rf.attrib.pop(qn(a), None)
        rf.set(qn("w:ascii"), FONT); rf.set(qn("w:hAnsi"), FONT)
    s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(before), Pt(3)
    s.paragraph_format.keep_with_next = True
    col = s.element.rPr.find(qn("w:color"))
    if col is not None:
        for at in ("w:themeColor", "w:themeShade", "w:themeTint"):
            col.attrib.pop(qn(at), None)
    pPr = s.element.get_or_add_pPr()
    for bdr in pPr.findall(qn("w:pBdr")):
        pPr.remove(bdr)


def runs(par, text, size=None, color=None):
    for tok in re.split(r"(\*\*.+?\*\*|\*.+?\*|`.+?`|\^\d+\^)", text):
        if not tok:
            continue
        if tok.startswith("**"):
            r = par.add_run(tok[2:-2]); r.bold = True
        elif tok.startswith("`"):
            r = par.add_run(tok[1:-1])
        elif tok.startswith("^"):
            r = par.add_run(tok[1:-1]); r.font.superscript = True
        elif tok.startswith("*"):
            r = par.add_run(tok[1:-1]); r.italic = True
        else:
            r = par.add_run(tok)
        if size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = color
    return par


def P(text, size=None, color=None, after=None, keep=False):
    p = runs(doc.add_paragraph(), text, size, color)
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.keep_with_next = keep
    return p


def H(text, level=1):
    doc.add_heading(text, level=level)


COUNT = {"Figure": 0, "Table": 0}
def num(kind, text):
    COUNT[kind] += 1
    return f"*{kind} {COUNT[kind]}: {text}*"


def bullets(items, container=None):
    for t in items:
        p = (container or doc).add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(2)
        runs(p, t)


def shade(cell, hex_):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hex_)
    tcPr.append(sh)


def borders(table, show=True):
    tblPr = table._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{side}")
        on = show and side in ("top", "bottom", "insideH")
        e.set(qn("w:val"), "single" if on else "nil")
        if on:
            e.set(qn("w:sz"), "4"); e.set(qn("w:color"), "CCCCCC")
        b.append(e)
    tblPr.append(b)


def keep_rows_together(table):
    for row in table.rows:
        trPr = row._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit"); trPr.append(cs)
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.keep_with_next = True


def spacer():
    """Gap after a table or a figure block: same 6 pt as after a paragraph."""
    q = doc.add_paragraph(); q.paragraph_format.space_after = Pt(0); q.paragraph_format.space_before = Pt(0)
    q.paragraph_format.line_spacing = Pt(6)
    r = q.add_run(); r.font.size = Pt(1)


def table(header, rows, widths, mono=False, bold_last=False, num_cols=(), caption=None, size=9):
    """Styled like a pandas DataFrame in a notebook: bold index column, line under the header,
    light grey stripes on every other row, cells right-aligned."""
    if caption:
        P(num("Table", caption), size=9.5, color=INK, after=2, keep=True).alignment = WD_ALIGN_PARAGRAPH.LEFT
    header = [""] + list(header)
    rows = [["…" if r[0] == "…" else str(i)] + (["" for _ in r] if r[0] == "…" else list(r)) for i, r in enumerate(rows)]
    widths = [0.6] + [w * (sum(widths) - 0.6) / sum(widths) for w in widths]
    num_cols = {j + 1 for j in num_cols}
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblPr = t._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{side}"); e.set(qn("w:val"), "nil"); b.append(e)
    tblPr.append(b)
    for i, row in enumerate([header] + rows):
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.width = Cm(widths[j])
            if i == 0:                                    # line under the header
                tcPr = c._tc.get_or_add_tcPr(); tb = OxmlElement("w:tcBorders")
                e = OxmlElement("w:bottom"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "6"); e.set(qn("w:color"), "000000")
                tb.append(e); tcPr.append(tb)
            elif i % 2 == 1:
                shade(c, "F5F5F5")
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.RIGHT      # pandas: all right-aligned
            r = p.add_run(str(val))
            r.font.size = Pt(size); r.font.name = FONT
            r._element.rPr.rFonts.set(qn("w:hAnsi"), FONT)
            if i == 0 or j == 0:
                r.bold = True
    keep_rows_together(t)
    spacer()
    return t


def figures(items, widths=None):
    """items: list of (image, caption) or (image, caption, [bullet texts]) → side by side, borderless."""
    n = len(items)
    widths = widths or [17 / n] * n
    t = doc.add_table(rows=1, cols=n)
    borders(t, show=False)
    for j, it in enumerate(items):
        c = t.cell(0, j); c.width = Cm(widths[j])
        p = c.paragraphs[0]
        if it[0].endswith(".png"):
            if it[1]:                                  # caption above the graph
                runs(p, num("Figure", it[1]), size=9.5, color=INK)
                p.paragraph_format.space_after = Pt(2); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p = c.add_paragraph()
            p.add_run().add_picture(FIG + it[0], width=Cm(widths[j] - 0.3))
        else:                                          # text cell
            p.paragraph_format.space_after = Pt(2)
            first = True
            for kind, txt in it[1]:
                if kind == "p":
                    q = p if first else c.add_paragraph()
                    runs(q, txt); q.paragraph_format.space_after = Pt(6)
                else:
                    q = c.add_paragraph(style="List Bullet") if not first else p
                    if first: q.style = doc.styles["List Bullet"]
                    runs(q, txt); q.paragraph_format.space_after = Pt(2)
                first = False
    for c in t.rows[0].cells:                          # nothing below the last line of a cell
        c.paragraphs[-1].paragraph_format.space_after = Pt(0)
    keep_rows_together(t)
    spacer()


def figure(img, caption, width=17):
    P(num("Figure", caption), size=9.5, color=INK, after=2, keep=True).alignment = WD_ALIGN_PARAGRAPH.LEFT
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(FIG + img, width=Cm(width))
    p.paragraph_format.space_after = Pt(0)
    spacer()


# ====================================================================== numbers read from results/
ho = pd.read_csv("results/07_holdout.csv").iloc[0]
comp = pd.read_csv("results/06_final_comparison.csv").groupby("model")["bal_acc (honest threshold)"].mean()
imp = pd.read_csv("results/07_permutation_importance.csv", index_col=0)
final_ba = comp.max()



# ====================================================================== title page (not counted in the 4 pages)
from docx.enum.text import WD_BREAK


def centered(text, size, color=INK, after=0, bold=False, italic=False, before=0):
    q = doc.add_paragraph(); q.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = q.add_run(text); r.font.size = Pt(size); r.font.color.rgb = color; r.bold = bold; r.italic = italic
    q.paragraph_format.space_after = Pt(after); q.paragraph_format.space_before = Pt(before)
    return q


# X logo in the top-right corner of every page (header)
sec.header_distance = Cm(0.8)
hp = sec.header.paragraphs[0]; hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
hp.add_run().add_picture(FIG + "logo_polytechnique.png", height=Cm(1.7))
# title page: same logo, no page number; numbering starts at 1 on the first page after it
sec.different_first_page_header_footer = True
fp = sec.first_page_header.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
fp.add_run().add_picture(FIG + "logo_polytechnique.png", height=Cm(1.7))
pg = OxmlElement("w:pgNumType"); pg.set(qn("w:start"), "0"); sec._sectPr.append(pg)
# page number bottom right
fq = sec.footer.paragraphs[0]; fq.alignment = WD_ALIGN_PARAGRAPH.RIGHT
for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
    r = fq.add_run(); r.font.size = Pt(10)
    if kind:
        fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), kind); r._r.append(fc)
    else:
        it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = text; r._r.append(it)
for _ in range(5):
    doc.add_paragraph()
centered("Predicting Customer Churn of a Music-Streaming Service", 20, bold=True, after=10)
centered("Kaggle Challenge: Churn Prediction 26/27", 14, after=14)
centered("December 2026", 15, bold=True, after=26)
q = doc.add_paragraph(); q.alignment = WD_ALIGN_PARAGRAPH.CENTER
q.add_run().add_picture(FIG + "cover.png", width=Cm(15))
q.paragraph_format.space_after = Pt(120)
for label, value in [("Programme: ", "Data Science and AI for Business"),
                     ("Course: ", "Python for Data Science"),
                     ("Authors: ", "Rita Najeddine, Alessandro Tavolato")]:
    q = doc.add_paragraph(); q.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = q.add_run(label); r.bold = True; r.font.size = Pt(12)
    r = q.add_run(value); r.font.size = Pt(12)
    q.paragraph_format.space_after = Pt(6)
doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

# ====================================================================== abstract
H("Abstract")
P("This report predicts which users of a music-streaming service will cancel their subscription in the 10 days "
  "following 20 November 2018, using the event logs of their activity. Only about 5% of users churn in such a window, "
  "and predictions are scored with balanced accuracy. Since the training data contains no labels for this period, we "
  "built a labelled dataset by replaying the task at 13 earlier dates. Our final model is a LightGBM classifier on 22 "
  f"features, tuned and selected on balanced accuracy. It reaches 0.700 in cross-validation, {ho['hold-out bal_acc']:.3f} "
  "on a hold-out set of unseen users and 0.690 on the public Kaggle leaderboard.")

# ====================================================================== 1
H("1. Introduction")
P("We work with the activity logs of a music-streaming app between 1 October and 20 November 2018. Each row is one "
  "action of one user, such as playing a song, giving a thumbs up, seeing an advertisement or visiting the settings. "
  "The training file contains 17.5 million events from 19,140 users and the test file 4.4 million events from 2,904 "
  "users. Both cover the same dates but contain different users. A user churns when they reach the page “Cancellation "
  "Confirmation”, after which they have no further activity. For every test user still subscribed on 20 November, we "
  "must predict whether they cancel within the next 10 days. Predictions are scored with balanced accuracy, the "
  "average of the share of churners and the share of non-churners correctly identified.")

P("Our approach followed six steps, which structure the rest of this report. First, we explored the data to "
  "understand its content, its missing values and how churners behave (Section 2). Second, since the training data "
  "has no labels after 20 November, we built a labelled training set by replaying the task at earlier dates (Section "
  "3.1). Third, we set up a validation protocol and simple baselines to compare every later model against (Section "
  "3.2). Fourth, we compared several types of models to find which ones generally perform well (Section 3.3). Fifth, "
  "we studied how a cancellation happens and designed new features on that basis, which gave the largest improvement "
  "(Section 3.4). Finally, we tuned the best models, chose the final one and checked it once on users kept aside from "
  "the start (Sections 3.5 and 4).")

# ====================================================================== 2
H("2. Data and Exploratory Analysis")
P("Each event has 19 columns describing the user (gender, location, device), the time, the session, the page, the "
  "subscription level (free or paid) and, for songs, the title, artist and length. A session is mostly a sequence of "
  "songs with other actions in between (Table 1).", keep=True)
table(["time", "session", "page", "level", "song", "artist"],
      [["2018-10-01 00:00:01", "22683", "NextSong", "paid", "Ich mache einen Spiegel…", "Popol Vuh"],
       ["2018-10-01 00:08:45", "22683", "NextSong", "paid", "Monster (Album Version)", "Skillet"],
       ["…", "", "", "", "", ""],
       ["2018-10-01 00:56:28", "22683", "Downgrade", "paid", "–", "–"]],
      [3.6, 1.5, 2.0, 1.2, 4.9, 3.8], num_cols=(1,), caption="First events of one user in the training data", size=9.5)
P("Some entries have missing values. Song, artist and length are empty for the 18% of events that are not songs. "
  "In the test file, user details are also missing for 15% of events. These are all “Logged Out” or “Guest” events, "
  "and they all belong to one placeholder identifier (1261737) grouping anonymous visitors. As a logged-out visitor "
  "cannot cancel, we removed it from the features and always predict 0 for it. We also dropped columns that repeat "
  "other information. For example, the timestamp duplicates the time, the HTTP status and method are determined by "
  "the page, and names carry no information.", keep=True)
table(["column", "missing in train", "missing in test", "reason"],
      [["song, artist, length", "18.3%", "30.3%", "event is not a song"],
       ["gender, names, location, device", "0%", "14.9%", "logged-out events of the anonymous visitor id"]],
      [5.0, 3.0, 3.0, 6.0], num_cols=(1, 2), caption="Missing values", size=9.5)
P("Among users still subscribed at a given date, between 4.3% and 5.8% cancel in the following 10 days, so "
  "positives represent about 5% of cases.")
figures([("text", [("p", "Churners also behave differently (Figure 1). They visit the Downgrade page, give thumbs down, "
                    "receive advertisements and open the settings more often, and give fewer thumbs up. These pages "
                    "come back in Section 3.4, where they turn out to be the only ones that lead to a cancellation.")]),
         ("page_ratio.png", "Share of each page in churners' activity divided by its share in non-churners' activity")],
        widths=[8.0, 9.0])

# ====================================================================== 3
H("3. Methodology")
H("3.1 Building a Labelled Training Set", 2)
P("The labels concern the 10 days after 20 November, but the training data also ends on that date, so no training "
  "user has this label. We therefore recreated the task at earlier dates, called cutoffs. At each cutoff, we keep the "
  "users still subscribed, compute their features from events before the cutoff only, and label them 1 if they cancel "
  "within the next 10 days. Stacking cutoffs provides more churners to learn from. We first used 7 cutoffs and finally "
  "13, every two days from 17 October to 10 November (Figure 2). The same user can therefore appear in up to 13 rows.")
figure("snapshot_timeline.png", "Construction of the training rows, showing three of the 13 cutoffs and the test situation",
       width=13.5)
P("With the 13 cutoffs, the final training set has 200,701 rows from 17,221 users, of which 5.0% are churners. The "
  "test set has one row per user at 20 November (2,903 users). A first version had 51 features describing recent activity, namely counts of events, songs, sessions and "
  "active days over 3, 7 and 14 days, visits to each page, rates per song (thumbs up, thumbs down, advertisements), days "
  "since the last event, subscription level, account age, gender and device. We checked that no information leaks "
  "from the future, since the features are unchanged when all events after the cutoff are deleted. Table 3 shows a few "
  "rows with some of the final features.")
table(["userId", "cutoff", "risk_all_smooth", "paid_share_all", "ads_per_song_smooth", "is_paid", "label"],
      [["1000025", "2018-10-17", "0.018", "0.963", "0.004", "1", "1"],
       ["1000035", "2018-10-17", "0.004", "0.091", "0.030", "1", "0"],
       ["1000035", "2018-10-19", "0.004", "0.563", "0.015", "1", "0"],
       ["1000035", "2018-10-21", "0.004", "0.602", "0.014", "1", "0"]],
      [1.8, 2.3, 2.9, 2.7, 3.4, 1.8, 2.1], num_cols=(2, 3, 4, 5, 6),
      caption="Training rows, where the same user appears at successive cutoffs", size=9.5)

H("3.2 Validation Protocol and Baselines", 2)
P("We first set aside 15% of the users still subscribed on 10 November (2,292 users, 99 churners) with all their rows. "
  "This hold-out set was scored only once, at the end. Every other decision used 5-fold cross-validation split by user, "
  "so that no user appears in both training and validation, as on Kaggle where test users are new. A model returns a "
  "probability, so a threshold is needed to predict 0 or 1. Because both classes count equally, the best threshold is "
  "low, close to the churn rate (about 0.05). It was always chosen on validation predictions. To compare features and "
  "models we also used the AUC, the probability that a random churner is scored above a random non-churner, which "
  "needs no threshold and is less noisy. As a reference, a simple rule that predicts churn (1) for users who gave three or more "
  "thumbs down in the last 14 days, and 0 otherwise, "
  "reaches a balanced accuracy of 0.638 in cross-validation, and a logistic regression on the 51 features reaches "
  "0.670 (0.639 on the public Kaggle leaderboard).")

H("3.3 Choice of Model Family", 2)
P("Before working on features and tuning, we wanted to know which types of models generally "
  "perform well on this problem, so that later work could focus on them. We compared nine types, each "
  "with two or three settings, on four versions of the feature set (Figure 3). Gradient-boosted trees "
  "(XGBoost, CatBoost, HistGradientBoosting and LightGBM) generally performed best, followed by random "
  "forests, logistic regression, a neural network and k-nearest neighbours. Trees capture "
  "interactions between features, for example a paid user who also gives many thumbs down, without "
  "scaling the data. The four feature sets were all 51 features, only the 14-day features (dropping the "
  "3-day and 7-day windows), all features except the rates per song and per session, and the 20 "
  "features with the best AUC on their own. Most models did as well with the 14-day features as "
  "with all 51, so the shorter windows added little. Removing the rates hurt, and the top 20 was "
  "clearly worse, as these were mostly near-duplicate activity counts. The best, XGBoost, reached a balanced accuracy of 0.678 in cross-validation "
  "and a public Kaggle score of 0.651.")
figure("model_heatmap.png", "Cross-validated AUC of nine models on four feature sets", width=12)

H("3.4 Feature Engineering and Selection", 2)
figures([("text", [("p", "This step produced the largest improvement. With the same XGBoost model and the same "
                    "validation users, it raised the AUC from 0.725 to 0.765 and balanced accuracy from 0.673 to 0.706, "
                    "and the public Kaggle score from 0.651 to 0.690. Testing every combination of features was "
                    "impossible, as 89 candidate features give 2^89^ subsets, and trying many of them on the same "
                    "validation data would select some by luck. Instead, we first studied how a cancellation happens, "
                    "then ranked the features by importance, and finally checked every removal on new validation "
                    "splits.")]),
         ("cancel_chance.png", "Share of visits immediately followed by a cancellation")], widths=[9.0, 8.0])
P("Looking at the page visited just before each cancellation revealed a clear pattern. A cancellation only ever "
  "follows four pages, namely Downgrade, Roll Advert (an advertisement), Settings and Thumbs Down. Each visit to one "
  "of them has a small chance of leading to a cancellation, which depends on the page and on the subscription level "
  "(Figure 4). The more often a user visits these pages, the higher their risk. This also explains why paid users "
  "churn more, as only they see the Downgrade page.")
P("Based on this, we added 38 features. The main one is a cancellation risk, the expected number of cancellations per day. For "
  "each user, we count the visits to each of the four pages over their whole history before the cutoff, multiply each "
  "count by the chance of that page, add the results and divide by the number of days the user has been observed. "
  "The same risk is also computed over the last 3, 7 and 14 days only. The chances themselves were estimated only on "
  "events before the first cutoff, so that no label information is used. We also measured habits over each user's whole history instead of the last 14 days, such as songs, "
  "sessions and page visits per day, and thumbs up, thumbs down and advertisements per song, with smoothed versions "
  "for users with few days of history. Finally, we added the share of activity as a paid user, session length and "
  "the time between sessions.")
figures([("text", [("p", "To reduce the 89 features, we used permutation importance, which measures how much the AUC "
                    "drops when one feature is shuffled. Thirty-one features had no effect, and the 24 most useful ones "
                    "scored better than all 89. Removing each remaining feature in turn showed that two were redundant, "
                    "leaving 22, mostly new whole-history features. In the final model, the most important are the "
                    "share of activity spent as a paid user, the smoothed cancellation risk and the number of "
                    "advertisements per song (Figure 5). With these features, a 14-day window was sufficient, and 13 "
                    "cutoffs performed better than 7.")]),
         ("importance.png", "Permutation importance of the ten most important features in the final model")],
        widths=[8.6, 8.4])
P("Finally, test users turned out to be slightly more active than training users (16.3% of training users were "
  "inactive in the last 14 days, against 9.5% in test). Because the model links activity to churn, it gives test users "
  "higher scores and flags more of them. This can mean two things. Either test users really churn more, and the "
  "threshold from cross-validation remains right, or they are simply more active without churning more, and that "
  "threshold flags too many of them. As the training data cannot tell these apart, we prepared two thresholds. "
  "Threshold A was chosen in cross-validation, and threshold B was raised in proportion to the higher average score "
  "of test users.")


H("3.5 Hyperparameter Tuning and Final Model Selection", 2)
P("We tuned XGBoost, LightGBM and CatBoost with Optuna, a library that chooses new settings based on previous trials "
  "and stops unpromising ones early. The search covered tree size, learning rate, number of trees, minimum leaf size, "
  "sampling of rows and features, and L1 and L2 penalties, for about 1,100 trials. A first search scored each trial on "
  "AUC, and a second one, for XGBoost and LightGBM, directly on balanced accuracy. For logistic regression and Lasso we "
  "tuned the penalty strength.")
figures([("text", [("p", "All tuned models were then compared on balanced accuracy, on five new validation splits "
                    f"(Figure 6). LightGBM from the balanced-accuracy search obtained the best average ({final_ba:.4f}) "
                    "and became our final model. The boosting models are close to each other, while the linear models "
                    "are clearly behind. Tuning added only 0.0016 compared with the hand-picked XGBoost of Section 3.4. "
                    "The final model uses 1,768 trees with five leaves each, a learning rate of 0.011, 69% of the rows "
                    "and 71% of the features per tree, and an L2 penalty of 8.5.")]),
         ("final_comparison.png", "Balanced accuracy on five new validation splits. Small dots show each split, large dots the "
          "mean, and the final model is in red")], widths=[7.2, 9.8])

# ====================================================================== 4
H("4. Results")
figures([("text", [("p", f"The hold-out set was scored once, after the final model had been chosen. The model "
                    f"reached a balanced accuracy of {ho['hold-out bal_acc']:.3f} and an AUC of {ho['hold-out AUC']:.3f}, "
                    f"correctly classifying {ho['churners caught']:.0%} of churners and {ho['stayers correct']:.0%} of "
                    f"non-churners. This is in line with cross-validation ({ho['CV bal_acc (dev)']:.3f}), so the model "
                    "generalises to new users. Figure 7 shows the predicted probabilities in cross-validation. Half of "
                    "the non-churners receive a score below 3%, while half of the churners score above 9%. Above the "
                    "threshold of 0.055 lie 70% of churners but also 30% of non-churners, because many churners "
                    "behave like non-churners until the day they cancel.")]),
         ("final_scores.png", "Predicted probabilities of churners and non-churners (out-of-fold)")], widths=[8.4, 8.6])
P("For the submission, the final model was retrained on all 200,701 rows. Threshold A (0.051) flags 44% of test users "
  "and threshold B (0.066) flags 34%, with public scores of 0.690 and 0.689. Table 4 summarises the progress.", keep=True)
table(["step", "model", "CV AUC", "CV balanced acc.", "Kaggle public"],
      [["baseline", "logistic regression, 51 features", "0.722", "0.670", "0.639"],
       ["model family", "XGBoost, 51 features, 7 cutoffs", "0.734", "0.678", "0.651"],
       ["features", "XGBoost, 22 features, 13 cutoffs", "0.760", "0.697", "0.690 / 0.698"],
       ["tuning", "LightGBM, tuned on balanced accuracy", "0.763", "0.700", "0.690 / 0.689"]],
      [2.4, 6.6, 1.8, 3.0, 3.2], bold_last=True, num_cols=(2, 3, 4),
      caption="Scores at each step (Kaggle scores for thresholds A and B)", size=9.5)

# ====================================================================== 5
H("5. Conclusion")
P("The decisive step of this project was understanding how a cancellation happens in the data. Since cancellations "
  "only follow four pages, a user's risk depends on how often they visit them, and measuring this over each user's "
  "whole history produced most of the improvement. Gradient-boosted trees and tuning brought smaller gains. The main "
  "limitation is noise, as the public leaderboard contains about 70 churners and the hold-out 99, so small differences "
  "between scores cannot be interpreted. Moreover, churners keep using the app normally until the day they cancel, so "
  "part of churn cannot be predicted from the logs. Because every decision was checked on new validation splits and "
  "the hold-out was used only once, the reported scores are honest estimates for new users.")

# ====================================================================== references
H("References")
for ref in [
    "Anthropic. (2026). Claude (Opus 5.5) [Large language model]. https://claude.ai",
]:
    q = P(ref, size=10, after=2)
    q.paragraph_format.left_indent = Cm(0.8); q.paragraph_format.first_line_indent = Cm(-0.8)
P("Claude (Anthropic) was used to assist with coding. The authors guided the process, made the decisions and "
  "understand the methods used.", size=10, after=0)

doc.save("report/report_generated.docx")
print("saved report/report_generated.docx")
