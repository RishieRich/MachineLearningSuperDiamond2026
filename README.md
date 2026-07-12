# Machine Learning Super Diamond 2026

A practical, notebook-first refresh of core machine learning algorithms using current scikit-learn conventions.

Initiated on 2026-07-12.

## Curriculum

| # | Topic | Learning task | Notebook |
|---|---|---|---|
| 01 | Linear Regression | Regression | `notebooks/01_linear_regression/linear_regression.ipynb` |
| 02 | Logistic Regression | Binary classification | `notebooks/02_logistic_regression/logistic_regression.ipynb` |
| 03 | Decision Trees | Classification | `notebooks/03_decision_trees/decision_trees.ipynb` |
| 04 | Random Forest | Classification | `notebooks/04_random_forest/random_forest.ipynb` |
| 05 | XGBoost | Classification | `notebooks/05_xgboost/xgboost.ipynb` |
| 06 | Support Vector Machines | Classification | `notebooks/06_svm/svm.ipynb` |
| 07 | Time Series | Forecasting with lag features | `notebooks/07_time_series/time_series.ipynb` |
| 08 | K-Nearest Neighbors | Multiclass classification | `notebooks/08_knn/knn.ipynb` |
| 09 | K-Means | Unsupervised clustering | `notebooks/09_kmeans/kmeans.ipynb` |
| 10 | Apriori | Association-rule mining | `notebooks/10_apriori/apriori.ipynb` |

K-Means is intentionally separated from classification because it is an unsupervised clustering algorithm.

## Setup

Python 3.13 is the reference interpreter. Python 3.11 or newer is required by the pinned scikit-learn and Matplotlib releases.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/generate_datasets.py
python -m ipykernel install --user --name ml-super-diamond-2026 --display-name "Python (ML Super Diamond 2026)"
jupyter lab
```

On macOS or Linux, activate with `source .venv/bin/activate`.

## Run and verify

Regenerate the deterministic CSV files:

```powershell
python scripts/generate_datasets.py
```

Rebuild notebook source files after changing `scripts/build_notebooks.py`:

```powershell
python scripts/build_notebooks.py
```

Execute every notebook in place:

```powershell
python scripts/run_notebooks.py
```

Run the package and dataset smoke checks:

```powershell
python -m unittest discover -s tests -v
```

## Project layout

```text
data/                  Deterministic sample CSV datasets
notebooks/             One focused learning notebook per algorithm
scripts/               Dataset, notebook-build, and execution utilities
src/ml_learning/       Shared loading, evaluation, and plotting helpers
tests/                 Fast smoke tests
requirements.txt       Fully pinned learning environment
```

The notebooks demonstrate exploration, preprocessing, train/test separation, fitting, evaluation, and interpretation. The datasets are synthetic and intended for education, not real-world decision-making.
