import sys
import numpy as np
import pandas as pd
from pathlib import Path
from joblib import load

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
)

from .config import DATA_RAW, MODEL_DIR, TARGET, RANDOM_STATE, TEST_SIZE, FP_COST, FN_COST


def load_and_clean() -> pd.DataFrame:
    df = pd.read_csv(DATA_RAW)

    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    return df


def business_cost(y_true, y_pred, fp_cost=FP_COST, fn_cost=FN_COST) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return fp_cost * fp + fn_cost * fn


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m src.evaluate <path_to_model.joblib>")

    model_path = sys.argv[1]
    model = load(model_path)
    model_tag = Path(model_path).stem

    df = load_and_clean()

    y = df[TARGET].astype(str).str.lower().map({"yes": 1, "no": 0})
    if y.isna().any():
        raise ValueError("Target mapping failed. Expected Churn values: Yes/No.")

    X = df.drop(columns=[TARGET])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    proba = model.predict_proba(X_test)[:, 1]

    roc = roc_auc_score(y_test, proba)
    pr = average_precision_score(y_test, proba)
    print("Loaded model:", model_path)
    print(f"ROC-AUC: {roc:.4f}")
    print(f"PR-AUC : {pr:.4f}")

    thresholds = np.linspace(0.05, 0.95, 19)

    rows = []
    for t in thresholds:
        y_pred = (proba >= t).astype(int)

        prec, rec, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average="binary", zero_division=0
        )
        cost = business_cost(y_test, y_pred)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

        rows.append((t, prec, rec, f1, cost, tp, fp, fn, tn))

    res = pd.DataFrame(
        rows,
        columns=["threshold", "precision", "recall", "f1", "cost", "TP", "FP", "FN", "TN"],
    )

    best_f1 = res.loc[res["f1"].idxmax()]
    best_cost = res.loc[res["cost"].idxmin()]

    print("\nBest threshold by F1:")
    print(best_f1[["threshold", "precision", "recall", "f1", "cost"]].to_string())

    print(f"\nBest threshold by Business Cost (FP={FP_COST}, FN={FN_COST}):")
    print(best_cost[["threshold", "precision", "recall", "f1", "cost"]].to_string())

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = MODEL_DIR / f"threshold_results_test_{model_tag}.csv"
    res.to_csv(out_csv, index=False)
    print(f"\nSaved -> {out_csv}")


if __name__ == "__main__":
    main()
