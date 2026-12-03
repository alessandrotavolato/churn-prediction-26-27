"""Shared code for validation and scoring, used by every modelling notebook.

The rules (same for every model, so scores are comparable):
  * hold-out = 15% of the users, their snapshot at the last cutoff (11-10); all their rows are removed from training
  * cross-validation on the rest, split BY USER (a user is never in training and validation at the same time)
  * a model gives a churn score; we choose the 0/1 threshold that maximises balanced accuracy
    on the out-of-fold scores (never on the hold-out or on Kaggle)
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from src.features import ANON_ID

NON_FEATURES = ("userId", "cutoff", "label")


def feature_columns(df):
    return [c for c in df.columns if c not in NON_FEATURES]


def split_holdout(df, frac=0.15, cutoff="2018-11-10", seed=42):
    """Put aside `frac` of the users still customers at `cutoff`.

    Returns (dev, holdout): holdout = those users' rows at `cutoff` (one row each, like the test set),
    dev = every row of all the other users (all cutoffs).
    """
    last = df[df["cutoff"] == pd.Timestamp(cutoff)]
    _, hold_users = train_test_split(last["userId"], test_size=frac, stratify=last["label"], random_state=seed)
    is_hold = df["userId"].isin(hold_users)
    holdout = df[is_hold & (df["cutoff"] == pd.Timestamp(cutoff))]
    dev = df[~is_hold]
    return dev.reset_index(drop=True), holdout.reset_index(drop=True)


def cv_predict(model, X, y, groups, n_splits=5, seed=0):
    """Out-of-fold churn scores: each row is scored by a model that never saw its user.

    Returns (scores, fold) where fold[i] = number of the fold in which row i was validated.
    """
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = np.zeros(len(y))
    fold = np.zeros(len(y), dtype=int)
    for k, (tr, va) in enumerate(cv.split(X, y, groups)):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        scores[va] = m.predict_proba(X.iloc[va])[:, 1]
        fold[va] = k
    return scores, fold


def best_threshold(y, scores):
    """Threshold on the scores that gives the best balanced accuracy (predict 1 if score >= threshold).

    Balanced accuracy = (share of churners caught + share of non-churners correctly left alone) / 2
                      = (TPR + (1 - FPR)) / 2, which the ROC curve gives for every possible threshold.
    """
    fpr, tpr, thr = roc_curve(y, scores)
    ba = (tpr + 1 - fpr) / 2
    i = int(np.argmax(ba))
    return float(thr[i]), float(ba[i])


def evaluate(name, y, scores, fold=None):
    """One line of the results table: AUC (ranking quality) + best balanced accuracy (the Kaggle metric)."""
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    thr, ba = best_threshold(y, scores)
    pred = scores >= thr
    row = {"model": name,
           "auc": roc_auc_score(y, scores) if len(np.unique(scores)) > 1 else 0.5,
           "bal_acc": ba,
           "threshold": thr,
           "churners_caught": pred[y == 1].mean(),        # TPR / recall
           "stayers_correct": (~pred)[y == 0].mean(),     # TNR / specificity
           "predicted_1_share": pred.mean()}
    if fold is not None:  # how much the AUC moves between folds = how noisy the comparison is
        row["auc_fold_std"] = np.std([roc_auc_score(y[fold == k], scores[fold == k]) for k in np.unique(fold)])
    return row


def make_submission(test_users, pred, path, example="example_submission.csv"):
    """Write the Kaggle file: one 0/1 per id of the example submission (anonymous id and unknown ids -> 0)."""
    ids = pd.read_csv(example)["id"]
    target = pd.Series(np.asarray(pred, dtype=int), index=pd.Index(test_users).astype(str))
    sub = pd.DataFrame({"id": ids, "target": target.reindex(ids.astype(str)).fillna(0).astype(int).values})
    assert sub.loc[sub["id"].astype(str) == ANON_ID, "target"].eq(0).all()
    sub.to_csv(path, index=False)
    return sub
