# Customer Churn Prediction

Final project for the Kaggle modeling competition. The goal is to predict the probability that a customer churns.
I compare four models on a held-out validation set: a rule-based baseline, k-NN (searching over k),
a decision tree, and gradient boosting.

## Project layout

```
.
├── main.py                 # Entry point that runs the entire pipeline
├── requirements.txt        # Python dependencies (pinned)
├── data/
│   ├── processed/          # Train/validation splits written by main.py
│   └── raw/                # train.csv, test.csv, sample_submission.csv (from Kaggle)
├── notebooks/
│   └── Final.ipynb         # Exploration and prototyping only
├── results/                # Plots, metrics table and the Kaggle submission
└── src/
    ├── data/
    │   ├── load_data.py    # Read/write CSV files
    │   ├── preprocess.py   # Cleaning, date features, median imputation
    │   └── split_data.py   # 70/30 stratified train/validation split
    ├── features/
    │   └── build_features.py   # Feature selection and one-hot encoding
    ├── models/
    │   ├── dumb_model.py   # Rule-based baseline
    │   ├── knn_model.py    # k-NN and the search over k
    │   └── train_model.py  # Decision tree, gradient boosting, final submission
    ├── utils/
    │   └── helper_functions.py  # Seed (123)
    └── visualization/
        ├── eda.py          # Exploratory plot
        └── performance.py  # Confusion matrices, metrics, ROC curves
```

`main.py` imports the modules in `src/` and runs them in order, printing each step as it goes.
The notebook was only for exploring and isn't part of the pipeline.

## Running the project

Python 3.14 was used. Install the pinned dependencies and run the pipeline from the project root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

It takes a few minutes, mostly the k-NN search and gradient boosting. Plots are saved to
`results/` rather than shown in windows. The random seed is 123.

## Method

- **Cleaning:** "none" in `Support Calls` becomes 0. Days between the due and payment dates
  (`calc_delay`) and the day of year of each date are computed.
- **Dropped:** `Customer Status` leaks the target, so I left it out.
- **Features:** Age, Tenure, Usage Frequency, Support Calls, Total Spend, Last Interaction,
  `calc_delay`, the two day-of-year columns, and one-hot encoded Gender and Contract Length.
- **Missing values:** filled with medians from the training split only (no leakage).
- **Split:** 70/30 stratified train/validation.
- **Baseline:** predicts churn when a customer has 5 or more support calls. Its probability is the
  training churn rate on each side of that rule.
- **k-NN:** standardized features; k chosen from 1–201 by validation AUC (scored on a 20,000-row
  validation sample for speed).
- **Decision tree:** `max_depth=8`, `min_samples_leaf=50`.
- **Gradient boosting:** 100 trees, learning rate 0.3, depth 3.
- **Submission:** the model with the highest validation AUC is refit on train + validation and
  predicts churn probabilities for `test.csv`.

## Validation results

| model | accuracy | precision | recall | specificity | F1 | AUC |
|---|---|---|---|---|---|---|
| baseline | 0.799 | 0.772 | 0.469 | 0.941 | 0.583 | 0.705 |
| 75-NN | 0.858 | 0.767 | 0.758 | 0.901 | 0.762 | 0.931 |
| decision tree | 0.893 | 0.753 | 0.958 | 0.865 | 0.843 | 0.944 |
| gradient boosting | 0.876 | 0.765 | 0.846 | 0.889 | 0.804 | 0.945 |

## Outputs (in `results/`)

- `confusion_matrix_<model>.png`: one per model
- `validation_metrics.csv` and `performance_comparison.png`: accuracy, precision, recall, specificity, F1, AUC
- `roc_curves.png`: all models on one plot
- `knn_k_sweep.png`: validation AUC against k
- `eda_churn_rates.png`: churn rate by contract length and support calls
- `submission.csv`: Kaggle submission
