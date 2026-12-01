# Churn Prediction – Kaggle Final Project

Predict which users of a music streaming service will **churn** (visit `Cancellation Confirmation`)
in the **10 days following the cutoff of 2018-11-20**, from their event logs (2018-10-01 → 2018-11-20).

- Evaluation metric: **balanced accuracy** (0/1 predictions, one row per test user)
- Train: 17.5M events, 19,140 users · Test: 4.4M events, 2,904 users (different users)

## Data
The data files are **not** in the repo (too large). Download them from the Kaggle competition page and put them
in the project root:
```
train.parquet
test.parquet
example_submission.csv
```

## Project structure
| File | Content |
|---|---|
| `01_data_exploration.ipynb` | Data exploration: columns explained, activity over time, churn statistics, churners vs non-churners |

More notebooks to come: dataset building (snapshots + features), baselines, models & tuning, final submission.

## Environment
Python 3.12 with `pandas`, `pyarrow`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`.

## Use of AI
AI assistants (Claude) were used to help with code and explanations. All methods are understood and explained
by the authors; details are disclosed in the report and slides.
