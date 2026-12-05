# Customer Churn Prediction

Predict customer churn from the Telco Customer Churn dataset and explore which customers may benefit from retention outreach.

**Python · scikit-learn · XGBoost · pandas**

## Methodology

- Clean TotalCharges, encode categorical variables and exclude customer ID from model features.
- Use an 80/20 stratified train/test split with random seed 42.
- Compare balanced Logistic Regression, Random Forest (300 trees) and XGBoost.
- Report ROC-AUC, confusion matrices, precision and recall.
- Rank features using normalized model-specific importance scores.
- Segment test customers using XGBoost scores: low (0–0.4), medium (>0.4–0.7), high (>0.7).

## Run locally

With Python installed, open a terminal at the repository root:

```bash
python -m venv .venv
```

Activate the environment (PowerShell: `.venv\Scripts\Activate.ps1`; Linux/macOS: `source .venv/bin/activate`), then:

```bash
python -m pip install -r requirements.txt
python churn.py
```

Keep `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the repository root.

## Outputs

The script prints model metrics, feature rankings and segment-level summaries, and displays a feature-importance chart. Model results should be reproduced in the local environment before quoting them.

## Limitations and next steps

- Fit categorical preprocessing inside a training-only pipeline.
- Select models and classification thresholds through stratified cross-validation.
- Evaluate probability calibration before treating scores as actual churn probabilities.
- Compare permutation importance and save evaluation plots and metrics.
- Risk tiers are exploratory, not validated business decisions.

This is an educational ML project, not a deployed retention system.
