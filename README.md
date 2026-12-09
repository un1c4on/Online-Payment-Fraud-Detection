# Online Payment Fraud Detection with Imbalanced Tabular Data

End-to-end machine learning pipeline on the [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) dataset: data quality checks, missing value imputation, synthetic data generation and a model comparison from a Perceptron baseline to gradient boosting and TabNet.

## Dataset and constraints

Payments that have identity (device) data, stratified sample of 50,000 rows.

| Requirement | Minimum | This project |
|---|---|---|
| Rows | 20,000 | 50,000 |
| Features | 20 (30% categorical) | 64 (53% categorical) |
| Missing values | 5% | 16.7% (natural) |
| Class imbalance | 1:3 | 1:11.7 |

Train and test are split **by time** (first 80% / last 20%), so the model is always tested on later payments.

## Pipeline

| Script | Step |
|---|---|
| `src/01_create_sample.py` | Join the two files, keep identity rows, stratified 50k sample |
| `src/02_time_split.py` | Time-based train/test split |
| `src/03_eda.py` | EDA: missingness (missingno), outliers (IQR), duplicates, validity |
| `src/04_mvi.py` | Imputation: median vs KNN vs MICE, masking experiment (NRMSE), missing flags |
| `src/05_frequency_encoding.py` | Frequency encoding of high-cardinality categoricals |
| `src/06_synthetic.py` | SMOTENC and CTGAN; KS, Wasserstein, correlation difference, TSTR/TRTR |
| `src/07_perceptron.py` | Perceptron baseline, GridSearchCV (incl. learning rate), learning curve |
| `src/08_gbdt.py` | LightGBM, XGBoost, CatBoost with Optuna and TimeSeriesSplit CV |
| `src/09_tabnet.py` | TabNet with a search over Nd/Na and decision steps |
| `src/10_final_plots.py` | ROC/PR curves, confusion matrix grid, feature importance, TabNet masks |

Scripts use `# %%` cells, so they open as notebooks in VS Code or Jupyter. Code comments are in Turkish; figures are in English.

## Results (test set, 10,000 payments)

| Model | PR-AUC | ROC-AUC | Macro-F1 |
|---|---|---|---|
| Perceptron | 0.486 | 0.834 | 0.684 |
| **LightGBM** | **0.724** | 0.932 | 0.807 |
| XGBoost | 0.723 | 0.932 | 0.804 |
| CatBoost | 0.707 | 0.935 | 0.805 |
| TabNet | 0.610 | 0.885 | 0.784 |

PR-AUC of random guessing is 0.093 (the test fraud rate).

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt torch
kaggle competitions download -c ieee-fraud-detection -p data/raw && unzip data/raw/ieee-fraud-detection.zip -d data/raw
for s in src/0*.py src/10_final_plots.py; do python "$s"; done
```

Figures are written to `reports/figures/`, logs to `reports/logs/`.
