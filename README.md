# Telco Customer Churn — Predictive Modeling

An end-to-end classification project on the IBM Watson Telco Customer Churn
dataset (7,043 customers): EDA, a defensible baseline model, a stronger
second model, and evaluation that goes beyond accuracy because the dataset is
class-imbalanced.

## What's in this repo

```
data/raw/telco_churn.csv               the public Telco Customer Churn dataset
notebooks/churn_prediction.ipynb       full EDA, modeling, and evaluation
output/                                charts, model comparison, predictions
```

## Approach

1. **Clean** — `TotalCharges` is stored as text with blank values for 11
   brand-new customers (zero tenure); converted to numeric and set to 0
   rather than dropped or imputed, since these are legitimate zero values,
   not missing data.
2. **EDA** — class balance (~73% stayed / ~27% churned), tenure and monthly
   charges vs churn, and churn rate by contract type.
3. **Baseline model** — Logistic Regression with `class_weight="balanced"`
   to account for the imbalance.
4. **Improved model** — Random Forest, same train/test split, same
   evaluation.
5. **Evaluation** — accuracy, precision, recall, F1, and ROC-AUC for both
   models, plus confusion matrices, because accuracy alone would hide how
   many churners each model actually catches.
6. **Feature importance** — what actually drives the Random Forest's
   predictions.

## Results (this run)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.739 | 0.505 | 0.783 | 0.614 | 0.842 |
| Random Forest | 0.757 | 0.529 | 0.786 | 0.632 | 0.844 |

Random Forest improves F1 by **2.9%** over baseline — a modest, honest
number, not an inflated one. Both models are evaluated on the same held-out
test set with the same metrics.

**Top churn drivers:** tenure, contract length (two-year contracts are
strongly protective), total/monthly charges, and fiber-optic internet
service. Customers on month-to-month contracts churn at a far higher rate
than customers on annual contracts — see Section 3 of the notebook.

## Tools

Python (Pandas, NumPy), Scikit-learn (Logistic Regression, Random Forest),
Matplotlib, Seaborn

## How to reproduce

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter nbconvert --to notebook --execute --inplace notebooks/churn_prediction.ipynb
```

---
*Resume bullet this supports: "Built and compared Logistic Regression and
Random Forest models on the Telco Customer Churn dataset in Scikit-learn,
evaluating on precision, recall, F1, and ROC-AUC due to class imbalance, and
identified contract type and tenure as the leading churn drivers."*
