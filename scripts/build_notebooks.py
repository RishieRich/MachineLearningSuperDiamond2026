"""Build the curriculum notebooks from reviewable Python source."""

from pathlib import Path
import hashlib
import json
import textwrap

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def cell_id(cell_type: str, source: str) -> str:
    """Return a stable nbformat cell identifier derived from its content."""
    digest = hashlib.sha1(f"{cell_type}:{source}".encode("utf-8")).hexdigest()
    return digest[:12]


def markdown(source: str) -> dict:
    cleaned = textwrap.dedent(source).strip()
    return {
        "cell_type": "markdown",
        "id": cell_id("markdown", cleaned),
        "metadata": {},
        "source": cleaned.splitlines(keepends=True),
    }


def code(source: str) -> dict:
    cleaned = textwrap.dedent(source).strip()
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id("code", cleaned),
        "metadata": {},
        "outputs": [],
        "source": cleaned.splitlines(keepends=True),
    }


def notebook(title: str, summary: str, cells: list[dict]) -> dict:
    introduction = markdown(
        f"""
        # {title}

        {summary}

        **Workflow:** inspect data, define a leakage-safe split, build a preprocessing/model pipeline,
        evaluate held-out predictions, and interpret the result. Random state `42` is used for reproducibility.
        """
    )
    return {
        "cells": [introduction, *cells],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


SETUP = """
# Locate the repository, expose the shared helper package, and use consistent plots.
from pathlib import Path
import sys

ROOT = next(path for path in (Path.cwd(), *Path.cwd().parents) if (path / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT / "src"))

from ml_learning import load_dataset
from ml_learning.plotting import set_plot_style

RANDOM_STATE = 42
set_plot_style()
"""


def linear_regression() -> dict:
    return notebook(
        "Linear Regression",
        "Predict house prices and inspect how a linear model represents numeric and categorical effects.",
        [
            code(SETUP + """
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml_learning import regression_metrics
"""),
            markdown("## 1. Load and inspect\n\nThe target is `price`; the other columns are candidate predictors."),
            code("""
# Load the synthetic housing sample and inspect both rows and summary statistics.
housing = load_dataset("housing.csv", ROOT)
display(housing.head())
display(housing.describe(include="all").T)

sns.scatterplot(data=housing, x="area_sqft", y="price", hue="neighbourhood", alpha=0.65)
plt.title("Price grows with area, with neighbourhood-level shifts")
plt.show()
"""),
            markdown("## 2. Split before fitting\n\nAll learned preprocessing lives inside the pipeline and is fitted only on training data."),
            code("""
# Hold out 20% before learning preprocessing or model parameters to prevent leakage.
X = housing.drop(columns="price")
y = housing["price"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)

numeric = X.select_dtypes(include="number").columns
categorical = X.select_dtypes(exclude="number").columns
preprocessor = ColumnTransformer(
    [
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore", drop="first"), categorical),
    ]
)
model = Pipeline([("preprocess", preprocessor), ("regressor", LinearRegression())])
model.fit(X_train, y_train)
predictions = model.predict(X_test)
regression_metrics(y_test, predictions).round(3)
"""),
            markdown("## 3. Diagnose and interpret\n\nResiduals should be pattern-free. Coefficients describe changes in the transformed feature space, not causal effects."),
            code("""
# Compare predictions with reality, inspect residuals, and rank transformed coefficients.
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.scatterplot(x=y_test, y=predictions, ax=axes[0])
limits = [min(y_test.min(), predictions.min()), max(y_test.max(), predictions.max())]
axes[0].plot(limits, limits, "--", color="black")
axes[0].set(xlabel="Actual price", ylabel="Predicted price", title="Actual vs predicted")
sns.scatterplot(x=predictions, y=y_test - predictions, ax=axes[1])
axes[1].axhline(0, linestyle="--", color="black")
axes[1].set(xlabel="Predicted price", ylabel="Residual", title="Residual check")
plt.tight_layout()
plt.show()

feature_names = model.named_steps["preprocess"].get_feature_names_out()
coefficients = pd.Series(model.named_steps["regressor"].coef_, index=feature_names)
coefficients.sort_values(key=abs, ascending=False).to_frame("coefficient").head(10)
"""),
            markdown("""
            ## What exactly was implemented

            1. The notebook loaded 600 synthetic house records containing area, bedrooms, age, distance, neighbourhood, and price.
            2. It separated `price` as the target and reserved 20% of the rows as an untouched test set.
            3. Numeric columns were median-imputed and standardised. The neighbourhood text column was one-hot encoded. Both operations were kept inside a `ColumnTransformer` so they learned only from training data.
            4. A `LinearRegression` model learned one coefficient for each transformed input. It then predicted prices for houses it had not seen during training.
            5. MAE shows the typical absolute price error, RMSE gives extra weight to large mistakes, and R2 compares the model with simply predicting the average price.
            6. Actual-versus-predicted and residual plots were added to reveal systematic errors. The coefficient table shows which transformed inputs have the largest linear association with price.

            **In simple terms:** the model learns a best-fit price formula from historical examples. It is a useful transparent baseline, but its coefficients describe associations rather than proving that any feature causes a price change.
            """),
        ],
    )


def churn_classifier(title: str, model_imports: str, model_code: str, interpretation: str) -> dict:
    return notebook(
        title,
        "Predict customer churn with mixed numeric and categorical features.",
        [
            code(SETUP + f"""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
{model_imports}

from ml_learning import classification_metrics
"""),
            markdown("## 1. Inspect the target and features"),
            code("""
# Load customer records, check class balance, and compare churn by contract type.
churn = load_dataset("customer_churn.csv", ROOT)
display(churn.head())
display(churn["churned"].value_counts(normalize=True).rename("proportion"))

sns.countplot(data=churn, x="contract", hue="churned")
plt.title("Churn counts by contract type")
plt.show()
"""),
            markdown("## 2. Stratified train/test split and pipeline\n\nStratification preserves the target ratio. Scaling and encoding are learned from training rows only."),
            code(f"""
# Build a leakage-safe preprocessing and classification pipeline on stratified data.
X = churn.drop(columns="churned")
y = churn["churned"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
numeric = X.select_dtypes(include="number").columns
categorical = X.select_dtypes(exclude="number").columns
preprocessor = ColumnTransformer(
    [
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
    ]
)
estimator = {model_code}
model = Pipeline([("preprocess", preprocessor), ("classifier", estimator)])
model.fit(X_train, y_train)
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]
classification_metrics(y_test, predictions, probabilities).round(3)
"""),
            markdown("## 3. Evaluate errors and ranking quality\n\nThe confusion matrix applies the default 0.5 threshold; ROC AUC evaluates ranking across thresholds."),
            code("""
# Visualise incorrect class decisions and probability ranking on held-out customers.
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
ConfusionMatrixDisplay.from_predictions(y_test, predictions, ax=axes[0], colorbar=False)
axes[0].set_title("Held-out confusion matrix")
RocCurveDisplay.from_predictions(y_test, probabilities, ax=axes[1])
axes[1].plot([0, 1], [0, 1], "--", color="grey")
axes[1].set_title("Held-out ROC curve")
plt.tight_layout()
plt.show()
"""),
            markdown(f"""
            ## What exactly was implemented

            1. The notebook loaded 900 synthetic customer records and used `churned` as the yes/no target.
            2. It created a stratified 80/20 split, preserving the churn proportion in both training and test data.
            3. Numeric features were median-imputed and standardised; contract and region were one-hot encoded. This preprocessing and the {title} estimator were joined in one pipeline to prevent leakage.
            4. The estimator learned from training customers, then produced both class predictions and churn probabilities for unseen test customers.
            5. Accuracy measures all correct decisions, F1 balances missed churners against false alarms, and ROC AUC measures how well probabilities rank churners above non-churners across thresholds.
            6. The confusion matrix exposes the exact error types, while the ROC curve displays ranking quality at different decision thresholds.

            **Model meaning:** {interpretation}

            **In simple terms:** this is an early-warning model. It assigns each customer a churn risk score, but the final action threshold should be chosen from business costs and validation data, never by tuning against the final test set.
            """),
        ],
    )


def decision_tree() -> dict:
    return notebook(
        "Decision Trees",
        "Learn non-linear decision rules for customer churn and visualise the fitted tree.",
        [
            code(SETUP + """
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
"""),
            markdown("## 1. Prepare data\n\nTrees do not require feature scaling, but categorical values still require numeric encoding."),
            code("""
# Encode categories, preserve numeric values, and fit a regularised decision tree.
churn = load_dataset("customer_churn.csv", ROOT)
X = churn.drop(columns="churned")
y = churn["churned"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
categorical = X.select_dtypes(exclude="number").columns
numeric = X.select_dtypes(include="number").columns
preprocessor = ColumnTransformer(
    [("numeric", "passthrough", numeric), ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical)]
)
tree = DecisionTreeClassifier(
    max_depth=4, min_samples_leaf=15, class_weight="balanced", random_state=RANDOM_STATE
)
model = Pipeline([("preprocess", preprocessor), ("classifier", tree)])
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print(classification_report(y_test, predictions, digits=3))
"""),
            markdown("## 2. Evaluate and inspect rules\n\nDepth and minimum leaf size regularise the tree; unrestricted trees commonly overfit."),
            code("""
# Display held-out errors beside the human-readable sequence of learned splits.
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
ConfusionMatrixDisplay.from_predictions(y_test, predictions, ax=axes[0], colorbar=False)
axes[0].set_title("Held-out confusion matrix")
plot_tree(
    model.named_steps["classifier"],
    feature_names=model.named_steps["preprocess"].get_feature_names_out(),
    class_names=["retained", "churned"],
    filled=True,
    rounded=True,
    fontsize=7,
    ax=axes[1],
)
axes[1].set_title("Regularised decision tree")
plt.tight_layout()
plt.show()
"""),
            code("""
# Rank the encoded inputs by their total contribution to impurity reduction.
importance = pd.Series(
    model.named_steps["classifier"].feature_importances_,
    index=model.named_steps["preprocess"].get_feature_names_out(),
).sort_values(ascending=False)
importance.head(10).to_frame("impurity_importance")
"""),
            markdown("""
            ## What exactly was implemented

            1. Customer churn data was split into stratified training and test sets, and categorical fields were one-hot encoded.
            2. A `DecisionTreeClassifier` learned a sequence of yes/no rules. Numeric features did not need scaling because a tree compares values with thresholds rather than distances.
            3. `max_depth=4` and `min_samples_leaf=15` limited complexity, while balanced class weights reduced bias toward the larger non-churn class.
            4. Predictions on unseen customers were summarised with precision, recall, F1, and a confusion matrix.
            5. The complete tree diagram shows each split, sample count, and predicted class. The importance table totals how much each encoded feature reduced node impurity.

            **In simple terms:** the tree behaves like a flowchart for churn decisions. Limiting its size makes the rules easier to read and less likely to memorise training customers. Feature importance is descriptive, not causal, and should be confirmed with stronger interpretation methods.
            """),
        ],
    )


def random_forest() -> dict:
    return notebook(
        "Random Forest",
        "Combine many decorrelated trees and use held-out permutation importance for interpretation.",
        [
            code(SETUP + """
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
"""),
            markdown("## 1. Fit a forest\n\nEach tree sees a bootstrap sample and a random subset of features, reducing variance relative to one tree."),
            code("""
# Fit 300 decorrelated trees and evaluate their majority-vote predictions.
churn = load_dataset("customer_churn.csv", ROOT)
X = churn.drop(columns="churned")
y = churn["churned"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
categorical = X.select_dtypes(exclude="number").columns
numeric = X.select_dtypes(include="number").columns
preprocessor = ColumnTransformer(
    [("numeric", "passthrough", numeric), ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical)]
)
forest = RandomForestClassifier(
    n_estimators=300, min_samples_leaf=4, class_weight="balanced_subsample",
    n_jobs=1, random_state=RANDOM_STATE,
)
model = Pipeline([("preprocess", preprocessor), ("classifier", forest)])
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print(classification_report(y_test, predictions, digits=3))
ConfusionMatrixDisplay.from_predictions(y_test, predictions, colorbar=False)
plt.title("Random forest: held-out confusion matrix")
plt.show()
"""),
            markdown("## 2. Permutation importance\n\nA feature is important when shuffling it degrades held-out ROC AUC. This measures reliance by the complete fitted pipeline."),
            code("""
# Shuffle one original feature at a time to measure its effect on held-out ROC AUC.
result = permutation_importance(
    model, X_test, y_test, scoring="roc_auc", n_repeats=12, random_state=RANDOM_STATE, n_jobs=1
)
importance = pd.DataFrame(
    {"feature": X.columns, "mean": result.importances_mean, "std": result.importances_std}
).sort_values("mean", ascending=False)
display(importance)

plt.errorbar(importance["mean"], importance["feature"], xerr=importance["std"], fmt="o")
plt.axvline(0, color="grey", linestyle="--")
plt.xlabel("Decrease in test ROC AUC after shuffling")
plt.title("Permutation importance")
plt.show()
"""),
            markdown("""
            ## What exactly was implemented

            1. Mixed customer features were encoded and passed to a `RandomForestClassifier` after a stratified train/test split.
            2. The forest fitted 300 decision trees. Each tree used a bootstrap sample and random feature choices, and the final class came from their combined vote.
            3. Balanced bootstrap weights addressed class imbalance, while a minimum leaf size of four reduced overly specific rules.
            4. The held-out classification report and confusion matrix measured performance on customers excluded from training.
            5. Permutation importance repeatedly shuffled each original test feature and recorded the resulting ROC AUC decrease. A larger decrease means the fitted pipeline relied more heavily on that feature.

            **In simple terms:** many varied trees usually make a more stable prediction than one tree. The importance chart explains model reliance, but correlated features may share importance and no ranking proves causation.
            """),
        ],
    )


def xgboost_notebook() -> dict:
    return notebook(
        "XGBoost",
        "Fit gradient-boosted trees through XGBoost's scikit-learn-compatible estimator.",
        [
            code(SETUP + """
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier
"""),
            markdown("## 1. Prepare and fit\n\nBoosting adds trees sequentially to correct prior errors. Learning rate and tree count jointly control capacity."),
            code("""
# Encode mixed data and fit sequential boosted trees with regularisation and sampling.
churn = load_dataset("customer_churn.csv", ROOT)
X = churn.drop(columns="churned")
y = churn["churned"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
categorical = X.select_dtypes(exclude="number").columns
numeric = X.select_dtypes(include="number").columns
preprocessor = ColumnTransformer(
    [("numeric", "passthrough", numeric), ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical)]
)
booster = XGBClassifier(
    objective="binary:logistic", n_estimators=250, max_depth=3, learning_rate=0.05,
    subsample=0.85, colsample_bytree=0.85, reg_lambda=1.0,
    eval_metric="logloss", n_jobs=2, random_state=RANDOM_STATE,
)
model = Pipeline([("preprocess", preprocessor), ("classifier", booster)])
model.fit(X_train, y_train)
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]
print(classification_report(y_test, predictions, digits=3))
print(f"Test ROC AUC: {roc_auc_score(y_test, probabilities):.3f}")
"""),
            markdown("## 2. Evaluate and inspect gain-based importance"),
            code("""
# Compare class errors and show which encoded features delivered the most model gain.
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ConfusionMatrixDisplay.from_predictions(y_test, predictions, ax=axes[0], colorbar=False)
axes[0].set_title("Held-out confusion matrix")
feature_names = model.named_steps["preprocess"].get_feature_names_out()
importance = pd.Series(
    model.named_steps["classifier"].feature_importances_, index=feature_names
).sort_values().tail(10)
importance.plot.barh(ax=axes[1])
axes[1].set_title("Top model feature importances")
axes[1].set_xlabel("Normalised gain")
plt.tight_layout()
plt.show()
"""),
            markdown("""
            ## What exactly was implemented

            1. Customer churn data was stratified into train and test sets, with categorical columns one-hot encoded in a pipeline.
            2. `XGBClassifier` built 250 shallow trees sequentially. Each new tree focused on errors left by the trees already fitted.
            3. A small learning rate, row sampling, column sampling, tree-depth control, and L2 regularisation were used to limit overfitting.
            4. The unseen test set produced precision, recall, F1, ROC AUC, and a confusion matrix.
            5. Gain-based importance summarised which encoded inputs most improved tree splits inside the booster.

            **In simple terms:** XGBoost is a team of trees built one after another, with each member correcting earlier mistakes. It is powerful for tabular data but sensitive to tuning. A production version should add validation-based early stopping and keep the test set untouched until the final evaluation.
            """),
        ],
    )


def time_series() -> dict:
    return notebook(
        "Time Series Forecasting",
        "Forecast monthly sales using lag features, chronological validation, and a naive baseline.",
        [
            code(SETUP + """
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

from ml_learning import regression_metrics
"""),
            markdown("## 1. Inspect temporal structure\n\nRandom shuffling would leak future patterns into training, so all splits remain chronological."),
            code("""
# Parse and sort the monthly index before plotting the sales history.
sales = load_dataset("monthly_sales.csv", ROOT)
sales["month"] = pd.to_datetime(sales["month"])
sales = sales.sort_values("month").set_index("month")
display(sales.head())
sales["sales"].plot(title="Monthly sales", ylabel="Sales")
plt.show()
"""),
            markdown("## 2. Engineer features using past observations only"),
            code("""
# Create lag and calendar features, then reserve the latest 24 months for testing.
series = sales.copy()
for lag in (1, 2, 3, 6, 12):
    series[f"lag_{lag}"] = series["sales"].shift(lag)
series["month_sin"] = (2 * 3.14159265 * series.index.month / 12).map(__import__("math").sin)
series["month_cos"] = (2 * 3.14159265 * series.index.month / 12).map(__import__("math").cos)
series = series.dropna()

X = series.drop(columns="sales")
y = series["sales"]
split = len(series) - 24
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]
print(f"Train: {X_train.index.min():%Y-%m} to {X_train.index.max():%Y-%m}")
print(f"Test:  {X_test.index.min():%Y-%m} to {X_test.index.max():%Y-%m}")
"""),
            markdown("## 3. Backtest, fit, and compare with a naive forecast\n\nTimeSeriesSplit creates expanding-window folds. The final 24 months remain untouched until evaluation."),
            code("""
# Backtest on expanding windows before fitting once and comparing with last month's sales.
model = HistGradientBoostingRegressor(
    max_iter=250, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0,
    random_state=RANDOM_STATE,
)
cv = TimeSeriesSplit(n_splits=5)
cv_rmse = -cross_val_score(
    model, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error"
)
print(f"Backtest RMSE: {cv_rmse.mean():.2f} +/- {cv_rmse.std():.2f}")

model.fit(X_train, y_train)
predictions = model.predict(X_test)
naive_predictions = X_test["lag_1"]
display(pd.DataFrame({
    "model": regression_metrics(y_test, predictions),
    "naive_lag_1": regression_metrics(y_test, naive_predictions),
}).round(3))
"""),
            code("""
# Plot the model, naive baseline, and actual values over the untouched test period.
comparison = pd.DataFrame({"actual": y_test, "model": predictions, "naive": naive_predictions})
comparison.plot(marker="o", title="Held-out 24-month forecast comparison")
plt.ylabel("Sales")
plt.show()
"""),
            markdown("""
            ## What exactly was implemented

            1. Monthly sales were parsed as dates, sorted chronologically, and plotted to reveal trend and seasonality.
            2. The model inputs used earlier sales values at lags 1, 2, 3, 6, and 12 months, plus promotion and cyclical month indicators. No future sales value was used to predict its own past.
            3. The latest 24 months were reserved as a final test period. Earlier observations were evaluated with five expanding `TimeSeriesSplit` windows instead of random folds.
            4. A regularised `HistGradientBoostingRegressor` learned non-linear relationships among lags, season, and promotion.
            5. MAE, RMSE, and R2 were compared with a naive forecast that simply repeats the previous month's sales. The final chart displays both forecasts against actual values.

            **In simple terms:** the model forecasts the next known month from information available before that month. Time order is protected throughout. This is a one-step educational forecast; recursive multi-month forecasting would need explicit handling of predictions used as future lag inputs.
            """),
        ],
    )


def knn() -> dict:
    return notebook(
        "K-Nearest Neighbors Classification",
        "Classify iris species by local neighbourhood after standardising feature scales.",
        [
            code(SETUP + """
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
"""),
            markdown("## 1. Inspect and split"),
            code("""
# Explore species separation and create a stratified train/test split.
iris = load_dataset("iris.csv", ROOT)
display(iris.head())
sns.pairplot(iris, hue="species", corner=True)
plt.show()

X = iris.drop(columns="species")
y = iris["species"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
)
"""),
            markdown("## 2. Tune neighbour count on training folds\n\nDistance-based methods require scaling. Grid search selects `k` without looking at the test labels."),
            code("""
# Scale distances and select neighbour count and weighting using training-only cross-validation.
pipeline = Pipeline([
    ("scale", StandardScaler()),
    ("classifier", KNeighborsClassifier()),
])
search = GridSearchCV(
    pipeline,
    {"classifier__n_neighbors": list(range(3, 18, 2)), "classifier__weights": ["uniform", "distance"]},
    cv=5,
    scoring="balanced_accuracy",
    n_jobs=1,
)
search.fit(X_train, y_train)
print("Best parameters:", search.best_params_)
predictions = search.predict(X_test)
print(classification_report(y_test, predictions, digits=3))
ConfusionMatrixDisplay.from_predictions(y_test, predictions, colorbar=False)
plt.title("KNN held-out confusion matrix")
plt.show()
"""),
            markdown("""
            ## What exactly was implemented

            1. The notebook loaded the four flower measurements and species label from the Iris dataset, then visualised pairwise feature separation.
            2. A stratified split reserved 25% of every species for final testing.
            3. `StandardScaler` placed all measurements on comparable scales because KNN decisions depend directly on distance.
            4. `GridSearchCV` used five training folds to choose odd neighbour counts from 3 to 17 and compare uniform with distance-weighted voting.
            5. The selected pipeline classified untouched flowers, and the classification report and confusion matrix showed per-species success and errors.

            **In simple terms:** KNN identifies a flower by looking at the labels of the most similar known flowers. Cross-validation chooses how many neighbours should vote without using the test answers. It is intuitive, but prediction becomes slower as the stored training set grows.
            """),
        ],
    )


def kmeans() -> dict:
    return notebook(
        "K-Means Clustering",
        "Discover customer segments without labels and assess compactness and separation.",
        [
            code(SETUP + """
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
"""),
            markdown("## 1. Inspect and scale\n\nK-Means minimises squared Euclidean distance, so feature scale directly affects the result."),
            code("""
# Inspect customer measurements and standardise them before distance-based clustering.
customers = load_dataset("customer_segments.csv", ROOT)
display(customers.head())
display(customers.describe().T)

scaler = StandardScaler()
scaled = scaler.fit_transform(customers)
"""),
            markdown("## 2. Compare candidate cluster counts\n\nInertia always decreases as clusters are added; silhouette score balances cohesion and separation."),
            code("""
# Compare possible values of k using both inertia and silhouette diagnostics.
records = []
for k in range(2, 9):
    candidate = KMeans(n_clusters=k, n_init="auto", random_state=RANDOM_STATE)
    labels = candidate.fit_predict(scaled)
    records.append({"k": k, "inertia": candidate.inertia_, "silhouette": silhouette_score(scaled, labels)})
scores = pd.DataFrame(records)
display(scores)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.lineplot(data=scores, x="k", y="inertia", marker="o", ax=axes[0])
sns.lineplot(data=scores, x="k", y="silhouette", marker="o", ax=axes[1])
axes[0].set_title("Elbow diagnostic")
axes[1].set_title("Silhouette diagnostic")
plt.tight_layout()
plt.show()
"""),
            markdown("## 3. Fit and profile the selected segmentation\n\nHere the synthetic data was designed with four broad groups; domain usefulness still matters more than a metric alone."),
            code("""
# Fit four segments, summarise their original-scale profiles, and project them for display.
kmeans = KMeans(n_clusters=4, n_init="auto", random_state=RANDOM_STATE)
customers["cluster"] = kmeans.fit_predict(scaled)
display(customers.groupby("cluster").mean().round(1))

projection = PCA(n_components=2).fit_transform(scaled)
plot_data = pd.DataFrame({"PC1": projection[:, 0], "PC2": projection[:, 1], "cluster": customers["cluster"].astype(str)})
sns.scatterplot(data=plot_data, x="PC1", y="PC2", hue="cluster", alpha=0.75)
plt.title("Customer clusters projected to two principal components")
plt.show()
"""),
            markdown("""
            ## What exactly was implemented

            1. Age, annual income, and spending score were loaded without any target label because this is unsupervised learning.
            2. All three measurements were standardised so one unit has a comparable distance meaning across features.
            3. Candidate solutions from 2 through 8 clusters were fitted. Inertia measured within-cluster compactness, while silhouette score measured both compactness and separation.
            4. Four clusters were selected for this intentionally four-group synthetic dataset. Their average original-scale values created understandable customer profiles.
            5. PCA reduced the three standardised features to two display dimensions so the cluster assignments could be plotted; PCA was used only for visualisation.

            **In simple terms:** K-Means groups similar customers without knowing any correct answer beforehand. Cluster numbers are arbitrary names, not customer classes. Business usefulness, stability, outliers, and cluster shape must be checked before treating these segments as real groups.
            """),
        ],
    )


def apriori_notebook() -> dict:
    return notebook(
        "Apriori Association Rules",
        "Find frequently co-purchased itemsets and derive directional market-basket rules.",
        [
            code(SETUP + """
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from mlxtend.frequent_patterns import apriori, association_rules
"""),
            markdown("## 1. Load one-hot transaction data\n\nApriori expects one row per basket and one boolean column per item."),
            code("""
# Convert integer item indicators into the boolean basket matrix expected by Apriori.
transactions = load_dataset("market_basket.csv", ROOT)
baskets = transactions.drop(columns="transaction_id").astype(bool)
display(transactions.head())
display(baskets.mean().sort_values(ascending=False).rename("item_support").to_frame())
"""),
            markdown("## 2. Mine frequent itemsets\n\nSupport is the proportion of all baskets containing an itemset. Higher thresholds reduce search space and noise."),
            code("""
# Keep item combinations that appear in at least 10% of all transactions.
itemsets = apriori(baskets, min_support=0.10, use_colnames=True, max_len=3)
itemsets["length"] = itemsets["itemsets"].map(len)
itemsets = itemsets.sort_values("support", ascending=False).reset_index(drop=True)
display(itemsets.head(15))
"""),
            markdown("## 3. Generate and rank rules\n\nConfidence is conditional probability. Lift above 1 means the pair occurs together more often than independence predicts."),
            code("""
# Derive directional rules, filter weak lift, and visualise the strongest relationships.
rules = association_rules(
    itemsets, metric="confidence", min_threshold=0.45, num_itemsets=len(baskets)
)
rules = rules.query("lift > 1.05").sort_values(["lift", "confidence"], ascending=False)
view = rules[["antecedents", "consequents", "support", "confidence", "lift"]].copy()
view["antecedents"] = view["antecedents"].map(lambda values: ", ".join(sorted(values)))
view["consequents"] = view["consequents"].map(lambda values: ", ".join(sorted(values)))
display(view.head(15))

sns.scatterplot(data=rules, x="support", y="confidence", size="lift", hue="lift", sizes=(40, 250))
plt.title("Association rules: support, confidence, and lift")
plt.show()
"""),
            markdown("""
            ## What exactly was implemented

            1. Five hundred transactions were loaded as a one-hot basket table where each item column says whether that item appeared in the transaction.
            2. Apriori searched for item combinations present in at least 10% of baskets and limited combinations to three items to keep results focused.
            3. Frequent itemsets were converted into directional rules such as `bread -> butter` using a minimum confidence of 45%.
            4. Rules with lift at or below 1.05 were removed. Support measures how common the full combination is, confidence measures how often the consequence follows the antecedent, and lift compares that confidence with the consequence's normal popularity.
            5. The final table ranks useful rules, and the scatter plot shows the trade-off between evidence, reliability, and lift.

            **In simple terms:** Apriori finds products that repeatedly appear together and expresses those patterns as shopping rules. These are associations rather than proof that one purchase causes another. A real retail use case should validate rules on later transactions before changing recommendations or promotions.
            """),
        ],
    )


def main() -> None:
    logistic = churn_classifier(
        "Logistic Regression",
        "from sklearn.linear_model import LogisticRegression",
        'LogisticRegression(max_iter=1_000, class_weight="balanced", random_state=RANDOM_STATE)',
        "Coefficients are linear effects on log-odds after preprocessing. Exponentiating a coefficient gives an odds ratio for a one-unit change in that transformed feature.",
    )
    svm = churn_classifier(
        "Support Vector Machines",
        "from sklearn.svm import SVC",
        'SVC(C=1.0, kernel="rbf", gamma="scale", class_weight="balanced", probability=True, random_state=RANDOM_STATE)',
        "The RBF kernel can model curved boundaries. `C` controls regularisation and `gamma` controls how local each training point's influence is; both should be tuned with cross-validation.",
    )
    curriculum = {
        "01_linear_regression/linear_regression.ipynb": linear_regression(),
        "02_logistic_regression/logistic_regression.ipynb": logistic,
        "03_decision_trees/decision_trees.ipynb": decision_tree(),
        "04_random_forest/random_forest.ipynb": random_forest(),
        "05_xgboost/xgboost.ipynb": xgboost_notebook(),
        "06_svm/svm.ipynb": svm,
        "07_time_series/time_series.ipynb": time_series(),
        "08_knn/knn.ipynb": knn(),
        "09_kmeans/kmeans.ipynb": kmeans(),
        "10_apriori/apriori.ipynb": apriori_notebook(),
    }
    for relative_path, content in curriculum.items():
        target = NOTEBOOKS / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8")
        print(f"Wrote {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
