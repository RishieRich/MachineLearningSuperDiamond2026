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
housing = load_dataset("housing.csv", ROOT)
display(housing.head())
display(housing.describe(include="all").T)

sns.scatterplot(data=housing, x="area_sqft", y="price", hue="neighbourhood", alpha=0.65)
plt.title("Price grows with area, with neighbourhood-level shifts")
plt.show()
"""),
            markdown("## 2. Split before fitting\n\nAll learned preprocessing lives inside the pipeline and is fitted only on training data."),
            code("""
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
            markdown("## Takeaways\n\n- Linear regression is a strong, interpretable baseline when relationships are approximately additive and linear.\n- RMSE penalises large errors more than MAE; R2 measures variance explained relative to a mean baseline.\n- Inspect residuals before trusting a single score."),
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
churn = load_dataset("customer_churn.csv", ROOT)
display(churn.head())
display(churn["churned"].value_counts(normalize=True).rename("proportion"))

sns.countplot(data=churn, x="contract", hue="churned")
plt.title("Churn counts by contract type")
plt.show()
"""),
            markdown("## 2. Stratified train/test split and pipeline\n\nStratification preserves the target ratio. Scaling and encoding are learned from training rows only."),
            code(f"""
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
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
ConfusionMatrixDisplay.from_predictions(y_test, predictions, ax=axes[0], colorbar=False)
axes[0].set_title("Held-out confusion matrix")
RocCurveDisplay.from_predictions(y_test, probabilities, ax=axes[1])
axes[1].plot([0, 1], [0, 1], "--", color="grey")
axes[1].set_title("Held-out ROC curve")
plt.tight_layout()
plt.show()
"""),
            markdown(f"## Interpretation\n\n{interpretation}\n\nAlways choose the decision threshold from business error costs and validation data, never from the final test set."),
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
importance = pd.Series(
    model.named_steps["classifier"].feature_importances_,
    index=model.named_steps["preprocess"].get_feature_names_out(),
).sort_values(ascending=False)
importance.head(10).to_frame("impurity_importance")
"""),
            markdown("## Takeaways\n\n- Trees capture interactions and non-linear thresholds without scaling.\n- Control complexity with depth, leaf size, pruning, or cross-validation.\n- Impurity importance is descriptive and can be biased; permutation importance is preferable for rigorous comparison."),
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
            markdown("## Takeaways\n\n- Random forests are robust non-linear baselines with little preprocessing.\n- More trees stabilise estimates but increase compute; leaf-size and feature controls still matter.\n- Correlated predictors can share permutation importance, so interpret rankings in context."),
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
            markdown("## Takeaways\n\n- Gradient boosting often excels on tabular data, but requires validation-based tuning.\n- Tune tree depth, learning rate, estimator count, row/column sampling, and regularisation together.\n- For production work, use a validation set for early stopping and preserve the test set for one final estimate."),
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
sales = load_dataset("monthly_sales.csv", ROOT)
sales["month"] = pd.to_datetime(sales["month"])
sales = sales.sort_values("month").set_index("month")
display(sales.head())
sales["sales"].plot(title="Monthly sales", ylabel="Sales")
plt.show()
"""),
            markdown("## 2. Engineer features using past observations only"),
            code("""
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
comparison = pd.DataFrame({"actual": y_test, "model": predictions, "naive": naive_predictions})
comparison.plot(marker="o", title="Held-out 24-month forecast comparison")
plt.ylabel("Sales")
plt.show()
"""),
            markdown("## Takeaways\n\n- Preserve order and use rolling or expanding-window validation.\n- Every forecast should beat a simple naive baseline.\n- Lag features must be available at prediction time; multi-step recursive forecasting needs a separate design."),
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
            markdown("## Takeaways\n\n- KNN makes few shape assumptions but prediction cost grows with training-set size.\n- Scaling is essential because distance defines neighbourhoods.\n- Small `k` can overfit; large `k` can smooth away meaningful local structure."),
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
customers = load_dataset("customer_segments.csv", ROOT)
display(customers.head())
display(customers.describe().T)

scaler = StandardScaler()
scaled = scaler.fit_transform(customers)
"""),
            markdown("## 2. Compare candidate cluster counts\n\nInertia always decreases as clusters are added; silhouette score balances cohesion and separation."),
            code("""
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
kmeans = KMeans(n_clusters=4, n_init="auto", random_state=RANDOM_STATE)
customers["cluster"] = kmeans.fit_predict(scaled)
display(customers.groupby("cluster").mean().round(1))

projection = PCA(n_components=2).fit_transform(scaled)
plot_data = pd.DataFrame({"PC1": projection[:, 0], "PC2": projection[:, 1], "cluster": customers["cluster"].astype(str)})
sns.scatterplot(data=plot_data, x="PC1", y="PC2", hue="cluster", alpha=0.75)
plt.title("Customer clusters projected to two principal components")
plt.show()
"""),
            markdown("## Takeaways\n\n- K-Means is clustering, not classification: cluster IDs have no predefined meaning.\n- Scale inputs and test stability across seeds or resamples.\n- It works best for roughly compact, similarly sized groups and is sensitive to outliers."),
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
transactions = load_dataset("market_basket.csv", ROOT)
baskets = transactions.drop(columns="transaction_id").astype(bool)
display(transactions.head())
display(baskets.mean().sort_values(ascending=False).rename("item_support").to_frame())
"""),
            markdown("## 2. Mine frequent itemsets\n\nSupport is the proportion of all baskets containing an itemset. Higher thresholds reduce search space and noise."),
            code("""
itemsets = apriori(baskets, min_support=0.10, use_colnames=True, max_len=3)
itemsets["length"] = itemsets["itemsets"].map(len)
itemsets = itemsets.sort_values("support", ascending=False).reset_index(drop=True)
display(itemsets.head(15))
"""),
            markdown("## 3. Generate and rank rules\n\nConfidence is conditional probability. Lift above 1 means the pair occurs together more often than independence predicts."),
            code("""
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
            markdown("## Takeaways\n\n- Association is not causation; promotions and popularity can confound rules.\n- Use support to ensure adequate evidence, confidence for reliability, and lift to compare against baseline popularity.\n- Validate useful rules on a later time period before acting on them."),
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
