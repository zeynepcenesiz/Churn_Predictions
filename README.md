# Telco Customer Churn — ML Pipeline + Cost-Sensitive Thresholding

## Goal

Build a reproducible churn prediction pipeline that outputs a **churn probability** (risk score) for each customer, then convert these probabilities into an **actionable retention decision rule** by selecting an operating threshold using:

- **F1 optimization** (standard ML objective)
- **Business-cost optimization** (business objective: FP vs FN tradeoff)

In practice: intervene when `P(churn) ≥ threshold`.

---

## Dataset

- **Telco Customer Churn** (CSV)
- Target: `Churn` ∈ {Yes, No}

---

## Method

### Preprocessing (reproducible pipeline)

- Drop identifier column: `customerID`
- Convert `TotalCharges` to numeric (blank values become NaN)
- Impute missing values (numeric: median, categorical: most frequent)
- One-hot encode categorical features
- Train/test split (stratified)

### Models compared

1. **Baseline:** Logistic Regression (`class_weight="balanced"`)
2. **Alternative:** HistGradientBoosting + **probability calibration** (isotonic)

---

## Evaluation

Metrics (test set):

- **ROC-AUC**: overall ranking quality
- **PR-AUC**: more informative for imbalanced churn data

Decision layer:

- Threshold sweep from 0.05 to 0.95
- Report best threshold by **F1**
- Report best threshold by **business cost** with:
  - FP cost = 1 (unnecessary retention action)
  - FN cost = 5 (missed churner)

---

## Results (Test Set)

### Baseline Logistic Regression

- ROC-AUC: **0.8413**
- PR-AUC : **0.6326**

Best threshold by **F1**:

- threshold: **0.55**
- precision: 0.5243, recall: 0.7513
- F1: **0.6176**
- cost (FP=1, FN=5): 720

Best threshold by **Business Cost** (FP=1, FN=5):

- threshold: **0.35**
- precision: 0.4478, recall: **0.9064**
- F1: 0.5995
- cost: **593**

Interpretation:

> Lowering the threshold increases recall (fewer missed churners) and reduces business cost, at the expense of precision.

### Model Comparison Summary

| model           | roc_auc |     pr_auc | best_cost_threshold | best_cost | best_cost_precision | best_cost_recall | best_f1_threshold | best_f1 |
| --------------- | ------: | ---------: | ------------------: | --------: | ------------------: | ---------------: | ----------------: | ------: |
| baseline_logreg |  0.8413 |     0.6326 |                0.35 |   **593** |              0.4478 |       **0.9064** |              0.55 |  0.6176 |
| hgb_calibrated  |  0.8339 | **0.6415** |                0.15 |       626 |              0.4332 |           0.9011 |              0.30 |  0.6157 |

## Figures (saved in `reports/figures/`)

- **Cost vs Threshold (test set)**: shows the business-cost optimum threshold for each model (FP=1, FN=5).
  ![Cost vs Threshold](reports/figures/cost_vs_threshold.png)
  The cost curve has a clear minimum, enabling a decision threshold to be selected directly from business objectives. Under FP=1 and FN=5, the baseline logistic regression achieves the lowest minimum cost (593 at threshold 0.35), while the calibrated boosting model achieves a higher minimum (626 at threshold 0.15). Therefore, the baseline model is preferred for the retention decision rule under this cost assumption.

- **Precision–Recall curves**: compare ranking performance under class imbalance (AP ≈ PR-AUC).
  ![PR curve baseline](reports/figures/pr_curve_baseline_model.png)
  baseline:The baseline model achieves AP ≈ 0.633. As recall increases toward ~0.9, precision decreases, reflecting the expected tradeoff when attempting to capture most churners.
  ![PR curve hgb](reports/figures/pr_curve_hgb_calibrated.png)
  calibrated:The calibrated boosting model achieves AP ≈ 0.642, slightly higher than the baseline, suggesting better ranking performance for churners under class imbalance. However, this does not automatically imply a better retention policy once asymmetric business costs are considered.

- **Calibration Curves (probability quality)**
  ![Calibration baseline](reports/figures/calibration_baseline_model.png)
  ![Calibration hgb](reports/figures/calibration_hgb_calibrated.png)

### Conclusion

While the calibrated boosting model slightly improves **PR-AUC** (0.6415 vs 0.6326), the baseline logistic regression achieves **lower expected business cost** under FP=1 and FN=5 (593 vs 626).  
Therefore, the **baseline model** is selected as the preferred model for a retention decision workflow under this objective.

---

## How to run

```bash
python -m src.train
python -m src.train_hgb_calibrated

python -m src.evaluate data/processed/baseline_model.joblib
python -m src.evaluate data/processed/hgb_calibrated.joblib

python -m src.compare_models
```
