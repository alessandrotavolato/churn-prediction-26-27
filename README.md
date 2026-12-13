# Churn Prediction – Kaggle Final Project

**Authors:** Rita Najeddine, Alessandro Tavolato
**Course:** Python for Data Science · X-HEC, Data Science and AI for Business
**Report:** [`report_and_presentation/Report_NAJEDDINE_Rita Najeddine_TAVOLATO_Alessandro.pdf`](report_and_presentation/Report_NAJEDDINE_Rita%20Najeddine_TAVOLATO_Alessandro.pdf)  
**Presentation:** [`report_and_presentation/Presentation_NAJEDDINE_Rita Najeddine_TAVOLATO_Alessandro.pptx`](report_and_presentation/Presentation_NAJEDDINE_Rita%20Najeddine_TAVOLATO_Alessandro.pptx)

Predict which users of a music streaming service will **churn** (visit `Cancellation Confirmation`) in the
**10 days after 2018-11-20**, from their event logs (2018-10-01 → 2018-11-20). Metric: **balanced accuracy**.
Train: 17.5M events, 19,140 users · Test: 4.4M events, 2,904 different users.

## Results
Final model: **LightGBM on 22 features**, trained on 13 cutoffs, tuned on balanced accuracy.
Hold-out (2,292 unseen users, scored once): **0.721** (AUC 0.768) · Kaggle private leaderboard: **0.650, 24th place**.

| Step | Model | CV AUC | CV bal. acc. | Kaggle public | Kaggle private |
|---|---|---|---|---|---|
| Baseline | logistic regression, 51 features | 0.722 | 0.670 | 0.639 | 0.598 |
| Model family | XGBoost, 51 features, 7 cutoffs | 0.734 | 0.678 | 0.651 | 0.599 |
| Features | XGBoost, 22 features, 13 cutoffs | 0.760 | 0.697 | 0.690 / 0.698 | 0.651 / 0.653 |
| Tuning (final) | LightGBM, 22 features | 0.763 | 0.700 | 0.690 / 0.689 | 0.650 / 0.637 |

Kaggle scores are for thresholds A / B (step 5). All submissions dropped by about 0.04 from public to private,
which points to noise (≈ 145 churners in the whole test set) rather than overfitting.

## Approach
1. **Explore** (`01`): churners visit Downgrade, Thumbs Down, ads and Settings more often.
2. **Build the dataset** (`02`, `src/features.py`): no labels exist after 11-20, so the task is replayed at earlier
   cutoffs: users still subscribed, features from past events only, label = churn in the next 10 days. Leakage check.
3. **Validation and baselines** (`03`): hold-out of 15% of users (99 churners), used once at the end; all other
   decisions by cross-validation split by user, with the 0/1 threshold tuned on validation predictions.
   Best simple rule 0.638, logistic regression 0.670.
4. **Compare models** (`04`): 9 model families on 4 feature sets → gradient boosting is best.
5. **Improve the features** (`05`), the largest gain: a cancellation only follows 4 pages, each with a small chance,
   so a new "cancel risk" feature (expected cancellations per day) plus whole-history habits → 89 features, reduced
   to **22** with permutation importance, drop-one and shadow-feature tests; 13 cutoffs every 2 days.
   AUC 0.725 → **0.765**, balanced accuracy 0.673 → **0.706**. Test users are more active than training users, so two
   thresholds are submitted: A chosen in cross-validation, B raised for the higher test scores.
6. **Tune** (`06`): ≈ 1,100 Optuna trials for XGBoost, LightGBM and CatBoost (on AUC, then balanced accuracy).
   On 5 new splits LightGBM wins (0.6976), just ahead of XGBoost and CatBoost; linear models ≈ 0.690.
7. **Final submission** (`07`): model fixed before the hold-out check (0.721 vs 0.699 in CV → no overfitting), then
   retrained on all 200,701 rows. Threshold A (0.051) beat B (0.066) on the private leaderboard.

## Project structure
| File | Content |
|---|---|
| `01_…` – `07_….ipynb` | One notebook per step, run in order |
| `src/` | Shared code: feature engineering (`features.py`), validation, thresholds and submissions (`modeling.py`) |
| `data/` | Generated tables (not in git), except `optuna_06.db`: the stored searches of notebook 06 |
| `results/`, `submissions/` | Results tables per notebook, files submitted to Kaggle |
| `report_and_presentation/` | Final report (PDF) and presentation slides (PPTX) |

## How to run
1. Put `train.parquet`, `test.parquet` and `example_submission.csv` from Kaggle in the project root (too large for git).
2. `pip install -r requirements.txt` (Python 3.12)
3. Run the notebooks in order from the project root. Notebook 06 loads the stored searches instead of re-running
   them (≈ 8 h).

## Disclaimer: use of AI and commit history
- **Use of AI.** Claude was used to help with the code, which allowed us to go deeper, experiment and learn in areas
  we would not have explored otherwise. Its outputs were reviewed by both of us, questioned further, and documented
  in the notebooks, which we both reviewed continuously.
- **Commits.** All commits come from Alessandro because we worked together on his laptop, going through the project
  in sequential order, and shared the work equally.
