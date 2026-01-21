import sys
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from joblib import load

from sklearn.model_selection import train_test_split
from sklearn.calibration import calibration_curve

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
        raise SystemExit("Usage: python -m src.plot_calibration_curve <path_to_model.joblib>")

    model_path = sys.argv[1]
    model = load(model_path)
    tag = Path(model_path).stem

    df = load_and_clean()
    y = df[TARGET].astype(str).str.lower().map({"yes": 1, "no": 0})
    X = df.drop(columns=[TARGET])

    # Same split protocol as other scripts
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    proba = model.predict_proba(X_test)[:, 1]

    # Calibration curve: fraction of positives vs predicted probability
    frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=10, strategy="quantile")

    plt.figure()
    plt.plot(mean_pred, frac_pos, marker="o", label="Model")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfectly calibrated")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Fraction of positives")
    plt.title(f"Calibration Curve ({tag})")
    plt.legend()
    plt.tight_layout()

    REPORT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORT_FIG_DIR / f"calibration_{tag}.png"
    plt.savefig(out_path, dpi=200)
    print("Saved ->", out_path)


if __name__ == "__main__":
    main()
