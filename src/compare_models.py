import pandas as pd
import numpy as np
from joblib import load

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
)

from .config import DATA_RAW, MODEL_DIR, TARGET, RANDOM_STATE, TEST_SIZE, FP_COST, FN_COST

def load_and_clean():
    df = pd.read_csv(DATA_RAW)
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df

def business_cost(y_true, y_pred, fp_cost=FP_COST, fn_cost=FN_COST):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return fp_cost * fp + fn_cost * fn

def eval_model(model, X_test, y_test):
    proba = model.predict_proba(X_test)[:, 1]
    roc = roc_auc_score(y_test, proba)
    pr = average_precision_score(y_test, proba)

    thresholds = np.linspace(0.05, 0.95, 19)
    rows = []
    for t in thresholds:
        y_pred = (proba >= t).astype(int)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average="binary", zero_division=0
        )
        cost = business_cost(y_test, y_pred)
        rows.append((t, prec, rec, f1, cost))

    res = pd.DataFrame(rows, columns=["threshold", "precision", "recall", "f1", "cost"])

    best_cost = res.loc[res["cost"].idxmin()]
    best_f1 = res.loc[res["f1"].idxmax()]

    return {
        "roc_auc": roc,
        "pr_auc": pr,
        "best_cost_threshold": float(best_cost["threshold"]),
        "best_cost": float(best_cost["cost"]),
        "best_cost_precision": float(best_cost["precision"]),
        "best_cost_recall": float(best_cost["recall"]),
        "best_f1_threshold": float(best_f1["threshold"]),
        "best_f1": float(best_f1["f1"]),
    }

def main():
    df = load_and_clean()

    y = df[TARGET].astype(str).str.lower().map({"yes": 1, "no": 0})
    X = df.drop(columns=[TARGET])

    # Single split for fair comparison
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    models = {
        "baseline_logreg": MODEL_DIR / "baseline_model.joblib",
        "hgb_calibrated": MODEL_DIR / "hgb_calibrated.joblib",
    }

    rows = []
    for name, path in models.items():
        model = load(path)
        metrics = eval_model(model, X_test, y_test)
        rows.append({"model": name, **metrics})

    out = pd.DataFrame(rows).sort_values(by="best_cost")
    print(out.to_string(index=False))

    out_path = MODEL_DIR / "model_comparison.csv"
    out.to_csv(out_path, index=False)
    print(f"\nSaved -> {out_path}")

if __name__ == "__main__":
    main()
