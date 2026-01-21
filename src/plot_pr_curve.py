import sys
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from joblib import load

from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve, average_precision_score

from .config import DATA_RAW, TARGET, RANDOM_STATE, TEST_SIZE, REPORT_FIG_DIR


def load_and_clean():
    df = pd.read_csv(DATA_RAW)
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m src.plot_pr_curve <path_to_model.joblib>")

    model_path = sys.argv[1]
    model = load(model_path)
    tag = Path(model_path).stem

    df = load_and_clean()
    y = df[TARGET].astype(str).str.lower().map({"yes": 1, "no": 0})
    X = df.drop(columns=[TARGET])

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    proba = model.predict_proba(X_test)[:, 1]
    prec, rec, _ = precision_recall_curve(y_test, proba)
    ap = average_precision_score(y_test, proba)

    plt.figure()
    plt.plot(rec, prec)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision–Recall Curve ({tag}) | AP={ap:.3f}")
    plt.tight_layout()

    REPORT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORT_FIG_DIR / f"pr_curve_{tag}.png"
    plt.savefig(out_path, dpi=200)
    print("Saved ->", out_path)


if __name__ == "__main__":
    main()
