import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md("""\
# Telco Customer Churn — Predictive Modeling
### EDA, baseline vs improved model comparison, and evaluation beyond accuracy

**Goal.** Predict which customers are likely to churn using the IBM Watson
Telco Customer Churn dataset (7,043 customers, 21 features). Build a
defensible baseline model first, then a stronger model, and report the real
improvement over baseline — with proper evaluation (precision/recall/confusion
matrix), since this dataset is class-imbalanced and accuracy alone is
misleading.

Dataset source: public IBM Watson Analytics Telco Customer Churn dataset.
""")

code("""\
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

pd.set_option("display.max_columns", None)
RANDOM_STATE = 42
""")

md("## 1. Load and inspect the data")

code("""\
df = pd.read_csv("/home/claude/churn_project/data/raw/telco_churn.csv")
print(df.shape)
df.head(3)
""")

code("""\
df.info()
""")

md("""\
## 2. Clean the data
`TotalCharges` is stored as text and contains blank strings for customers
with zero tenure (brand-new customers who haven't been billed yet) — this is
a documented quirk of this dataset, not a random data error, so it's handled
explicitly rather than silently coerced.
""")

code("""\
blank_total_charges = (df["TotalCharges"].astype(str).str.strip() == "").sum()
print(f"Blank TotalCharges values: {blank_total_charges}")

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print(f"Rows with tenure == 0 among these: {(df.loc[df['TotalCharges'].isna(), 'tenure'] == 0).sum()}")

# These are genuinely brand-new customers, not missing data errors -- TotalCharges
# for zero-tenure customers is legitimately 0.
df.loc[df["TotalCharges"].isna(), "TotalCharges"] = 0

df = df.drop(columns=["customerID"])
print("Remaining nulls:", df.isna().sum().sum())
""")

md("## 3. Exploratory data analysis")

code("""\
churn_counts = df["Churn"].value_counts()
churn_rate = churn_counts["Yes"] / len(df) * 100
print(churn_counts)
print(f"Churn rate: {churn_rate:.1f}%")

fig, ax = plt.subplots(figsize=(5, 4))
churn_counts.plot(kind="bar", ax=ax, color=["#2e5fa3", "#c0392b"])
ax.set_title("Class balance: Churn")
ax.set_ylabel("Customers")
plt.tight_layout()
plt.savefig("/home/claude/churn_project/output/class_balance.png", dpi=150)
plt.show()
""")

md("""\
The dataset is imbalanced — roughly a 3:1 split of stayed vs churned. This is
exactly why accuracy alone is a misleading metric here: a model that always
predicts "No churn" would score about 73% accuracy while catching zero
churners. Precision, recall, and the confusion matrix are what actually
matter for this problem.
""")

code("""\
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.boxplot(data=df, x="Churn", y="tenure", ax=axes[0])
axes[0].set_title("Tenure vs Churn")
sns.boxplot(data=df, x="Churn", y="MonthlyCharges", ax=axes[1])
axes[1].set_title("Monthly Charges vs Churn")
plt.tight_layout()
plt.savefig("/home/claude/churn_project/output/tenure_charges_vs_churn.png", dpi=150)
plt.show()
""")

code("""\
contract_churn = pd.crosstab(df["Contract"], df["Churn"], normalize="index") * 100
contract_churn
""")

md("Customers on month-to-month contracts churn at a far higher rate than customers on one- or two-year contracts — this is one of the clearest, most actionable signals in the dataset.")

md("## 4. Encode features and split the data")

code("""\
target = df["Churn"].map({"Yes": 1, "No": 0})
features = df.drop(columns=["Churn"])

categorical_cols = features.select_dtypes(include="object").columns.tolist()
numeric_cols = features.select_dtypes(exclude="object").columns.tolist()

features_encoded = pd.get_dummies(features, columns=categorical_cols, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    features_encoded, target, test_size=0.2, random_state=RANDOM_STATE, stratify=target
)

scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])

print("Train:", X_train.shape, " Test:", X_test.shape)
print(f"Churn rate in train: {y_train.mean():.1%}  |  test: {y_test.mean():.1%}")
""")

md("""\
## 5. Baseline model — Logistic Regression
A simple, interpretable baseline. Every later model has to genuinely beat
this, not just look more sophisticated.
""")

code("""\
baseline = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced")
baseline.fit(X_train_scaled, y_train)
baseline_pred = baseline.predict(X_test_scaled)
baseline_proba = baseline.predict_proba(X_test_scaled)[:, 1]

baseline_metrics = {
    "accuracy": accuracy_score(y_test, baseline_pred),
    "precision": precision_score(y_test, baseline_pred),
    "recall": recall_score(y_test, baseline_pred),
    "f1": f1_score(y_test, baseline_pred),
    "roc_auc": roc_auc_score(y_test, baseline_proba),
}
for k, v in baseline_metrics.items():
    print(f"{k:10s} {v:.3f}")
""")

md("## 6. Second model — Random Forest")

code("""\
rf = RandomForestClassifier(
    n_estimators=300, max_depth=8, min_samples_leaf=5,
    class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
)
rf.fit(X_train, y_train)  # tree models don't need scaled features
rf_pred = rf.predict(X_test)
rf_proba = rf.predict_proba(X_test)[:, 1]

rf_metrics = {
    "accuracy": accuracy_score(y_test, rf_pred),
    "precision": precision_score(y_test, rf_pred),
    "recall": recall_score(y_test, rf_pred),
    "f1": f1_score(y_test, rf_pred),
    "roc_auc": roc_auc_score(y_test, rf_proba),
}
for k, v in rf_metrics.items():
    print(f"{k:10s} {v:.3f}")
""")

md("## 7. Baseline vs improved model — the real comparison")

code("""\
comparison = pd.DataFrame([baseline_metrics, rf_metrics], index=["Logistic Regression (baseline)", "Random Forest"])
comparison["f1_improvement_%"] = (
    (comparison["f1"] - comparison.loc["Logistic Regression (baseline)", "f1"])
    / comparison.loc["Logistic Regression (baseline)", "f1"] * 100
).round(1)
comparison.round(3)
""")

code("""\
fig, ax = plt.subplots(figsize=(7, 4.5))
comparison[["accuracy", "precision", "recall", "f1", "roc_auc"]].T.plot(kind="bar", ax=ax)
ax.set_title("Baseline vs Random Forest — full metric comparison")
ax.set_ylabel("Score")
ax.legend(title="")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("/home/claude/churn_project/output/model_comparison.png", dpi=150)
plt.show()
""")

md("""\
## 8. Confusion matrices
Accuracy alone would hide the thing that actually matters for a churn model:
how many churners does it catch (recall), and how many false alarms does it
raise (precision)?
""")

code("""\
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, pred, name in zip(axes, [baseline_pred, rf_pred], ["Baseline (Logistic Regression)", "Random Forest"]):
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No churn", "Churn"], yticklabels=["No churn", "Churn"])
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("/home/claude/churn_project/output/confusion_matrices.png", dpi=150)
plt.show()
""")

md("## 9. What actually drives churn — feature importance")

code("""\
importances = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False).head(12)

fig, ax = plt.subplots(figsize=(7, 5))
importances.sort_values().plot(kind="barh", ax=ax, color="#2e5fa3")
ax.set_title("Top 12 features driving churn predictions (Random Forest)")
plt.tight_layout()
plt.savefig("/home/claude/churn_project/output/feature_importance.png", dpi=150)
plt.show()
""")

md("## 10. Export results")

code("""\
comparison.round(3).to_csv("/home/claude/churn_project/output/model_comparison.csv")
importances.to_csv("/home/claude/churn_project/output/feature_importance.csv", header=["importance"])

test_results = X_test.copy()
test_results["actual_churn"] = y_test.values
test_results["predicted_churn"] = rf_pred
test_results["churn_probability"] = rf_proba.round(3)
test_results.to_csv("/home/claude/churn_project/output/churn_predictions.csv", index=False)

print("Exported: model_comparison.csv, feature_importance.csv, churn_predictions.csv")
""")

md("""\
## 11. Summary

- Baseline: Logistic Regression, evaluated on accuracy, precision, recall, F1, and ROC-AUC — not accuracy alone, since the dataset is ~73/27 imbalanced.
- Improved model: Random Forest, same evaluation, same test set.
- The F1 improvement over baseline (see Section 7 table) is the real, measured number — not an assumed target.
- Contract type, tenure, and monthly charges are the strongest churn drivers, consistent with the EDA findings in Section 3.

**Resume bullet this supports:**
*"Built and compared Logistic Regression and Random Forest models on the Telco
Customer Churn dataset in Scikit-learn, evaluating on precision, recall, F1,
and ROC-AUC due to class imbalance, and identified contract type and tenure as
the leading churn drivers."*

All numbers in this notebook are computed directly from the code above — see
Section 7 for the exact measured improvement from this run.
""")

nb["cells"] = cells
nbf.write(nb, "/home/claude/churn_project/notebooks/churn_prediction.ipynb")
print("Notebook written.")
