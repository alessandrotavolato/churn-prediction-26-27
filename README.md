# Churn Prediction – Kaggle Final Project

**Authors:** Rita Najeddine, Alessandro Tavolato
**Course:** Python for Data Science · X-HEC, Data Science and AI for Business
**Report:** [`report/Report_NAJEDDINE_Rita Najeddine_TAVOLATO_Alessandro.pdf`](report/Report_NAJEDDINE_Rita%20Najeddine_TAVOLATO_Alessandro.pdf)

Predict which users of a music streaming service will **churn** (visit `Cancellation Confirmation`)
in the **10 days following 2018-11-20**, from their event logs (2018-10-01 → 2018-11-20).

- Evaluation metric: **balanced accuracy** (0/1 predictions, one row per test user)
- Train: 17.5M events, 19,140 users · Test: 4.4M events, 2,904 users (different users)

## Results
Final model: **LightGBM on 22 features**, trained on snapshots at 13 cutoffs, tuned on balanced accuracy.

| | Balanced accuracy |
|---|---|
| Cross-validation (by user) | 0.700 |
| Hold-out (2,292 unseen users, scored once) | 0.721 (AUC 0.768) |
| Kaggle public leaderboard | 0.690 |
| Kaggle private leaderboard | **0.650 (24th place)** |

| Step | Model | CV AUC | CV bal. acc. | Kaggle public | Kaggle private |
|---|---|---|---|---|---|
| Baseline | logistic regression, 51 features | 0.722 | 0.670 | 0.639 | 0.598 |
| Model family | XGBoost, 51 features, 7 cutoffs | 0.734 | 0.678 | 0.651 | 0.599 |
| Features | XGBoost, 22 features, 13 cutoffs | 0.760 | 0.697 | 0.690 / 0.698 | 0.651 / 0.653 |
| Tuning (final) | LightGBM, 22 features | 0.763 | 0.700 | 0.690 / 0.689 | 0.650 / 0.637 |

Kaggle scores are for thresholds A / B (see step 7). Every submission dropped by about 0.04 from public to private,
so the gap reflects noise between the two halves of the test set (≈ 145 churners in total) rather than overfitting.

## Approach
**1. Explore the data** (`01_data_exploration`): columns, activity over time, churn statistics,
churners vs non-churners. Churners visit Downgrade, Thumbs Down, ads and Settings more often.

**2. Build the dataset** (`src/features.py`, `02_build_dataset`): the training data has no labels after 11-20, so the
task is replayed at earlier cutoffs. At each cutoff: users still subscribed, features from past events only, label =
churn in the next 10 days. First version: 7 cutoffs, 51 features over 3 / 7 / 14-day windows, leakage check.

**3. Validation and baselines** (`03_baselines`): hold-out of 15% of users (cutoff 11-10, 99 churners), scored only
once at the end; every other decision by cross-validation split by user. One `evaluate()` function (balanced accuracy
+ AUC), 0/1 threshold tuned on validation predictions. Simple rules reach ≈ 0.64 (≥ 3 thumbs down → churn), logistic
regression with class weights 0.670 (AUC 0.722). First submission: public 0.639 (anonymous id `1261737` → 0).

**4. Compare models** (`04_models`): 9 model families (logistic regression, kNN, neural net, random forest, extra
trees, HistGB, LightGBM, XGBoost, CatBoost), each lightly tuned with its own preprocessing (log + scaling for linear
models / kNN / neural net), on four feature sets (all 51 / top 20 / 14-day only / without rates). Gradient boosting
is best: XGBoost CV AUC 0.734, balanced accuracy 0.678, public 0.651.

**5. Improve the features** (`05_features`), the largest gain:
- Train/test shift is mild (adversarial AUC 0.59) but test users are more active → two thresholds submitted from
  here on: A chosen in cross-validation, B raised in proportion to the higher test scores
- "Cancel" only ever follows Downgrade, Roll Advert, Settings or Thumbs Down, each visit with a small chance
  depending on the page and level → new feature: expected cancellations per day ("cancel risk")
- Habits over each user's whole history (songs, sessions, thumbs and ads per day / per song, smoothed), paid share,
  session length → 89 features
- Selection: permutation importance and SHAP (31 of 89 useless, best 24 beat all 89), then drop-one and add-back
  tests with fake "shadow" features → **22 final features**
- Window 7 / 14 / 21 / 28 days no longer matters once history features exist (kept 14); cutoffs 1 / 3 / 7 / 13 / 25
  and recency weighting compared → 13 cutoffs every 2 days, no weighting
- Same model and validation rows: AUC 0.725 → **0.765**, balanced accuracy 0.673 → **0.706**, public 0.651 → 0.690

**6. Tune and choose the final model** (`06_tuning`): Optuna searches for XGBoost, LightGBM and CatBoost (≈ 1,100
trials in total, first scored on AUC, then on balanced accuracy for XGBoost and LightGBM); penalty C tuned for logistic
regression and Lasso. Final comparison on 5 new validation splits: **LightGBM 0.6976** > XGBoost 0.6969 > CatBoost
0.6956 ≫ linear models ≈ 0.690. Tuning adds +0.0016 over the hand-picked XGBoost of step 5. An ensemble was also
tried (better AUC, not better balanced accuracy; Kaggle public 0.690 / 0.689) and not kept.

**7. Final submission** (`07_final_submission`): final model fixed **before** the hold-out. Hold-out balanced accuracy
**0.721** (AUC 0.768, CV predicted 0.699) → no overfitting. Check of the threshold B assumption: scores rank users
correctly but run ≈ 16% high in the most recent period → mild support for B, so both kept. Retrained on all 200,701 rows; threshold A = 0.051 flags
44% of test users, B = 0.066 flags 34%. Both selected on Kaggle: public 0.690 / 0.689, private **0.650** / 0.637,
so threshold A was the better choice. An earlier version of the final model scored 0.698 / 0.692 public; the two
versions differ on only 2–3% of test users.

## Project structure
| File | Content |
|---|---|
| `01_data_exploration.ipynb` … `07_final_submission.ipynb` | One notebook per step above, run in order |
| `src/features.py` | Loading, labels, feature engineering (`build_features`, cancel-risk and history features), train/test set builders |
| `src/modeling.py` | Hold-out split, cross-validation by user, threshold tuning, `evaluate()`, submission file |
| `data/` | Generated by notebooks 02 and 05 (not in git), except `optuna_06.db`: the stored Optuna searches of notebook 06 |
| `results/` | Results tables (one CSV / JSON per notebook) |
| `submissions/` | Files submitted to Kaggle |
| `report/` | Final report (PDF); `figures/` generated from the data and `results/` by `make_figures.py` |

## How to run
1. Download `train.parquet`, `test.parquet` and `example_submission.csv` from the Kaggle competition page and put them
   in the project root (not in the repo, too large).
2. Install the environment (Python 3.12): `pip install -r requirements.txt`
3. Run the notebooks from the project root, in order (01 → 07). Notebook 06 loads the stored Optuna searches from
   `data/optuna_06.db` instead of re-running them (≈ 8 h of computing).

## Use of AI
AI assistants (Claude) were used to help with code and explanations. All methods are understood and explained
by the authors; details are disclosed in the report.
