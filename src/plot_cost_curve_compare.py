import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from .config import MODEL_DIR, REPORT_FIG_DIR


def main():
    # These files are produced by: python -m src.evaluate <model_path>
    base_csv = MODEL_DIR / "threshold_results_test_baseline_model.csv"
    hgb_csv = MODEL_DIR / "threshold_results_test_hgb_calibrated.csv"

    df_base = pd.read_csv(base_csv)
    df_hgb = pd.read_csv(hgb_csv)

    plt.figure()
    plt.plot(df_base["threshold"], df_base["cost"], label="baseline_logreg")
    plt.plot(df_hgb["threshold"], df_hgb["cost"], label="hgb_calibrated")
    plt.xlabel("Threshold")
    plt.ylabel("Business cost (FP=1, FN=5)")
    plt.title("Cost vs Threshold (test set)")
    plt.legend()
    plt.tight_layout()

    REPORT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORT_FIG_DIR / "cost_vs_threshold.png"
    plt.savefig(out_path, dpi=200)
    print("Saved ->", out_path)


if __name__ == "__main__":
    main()
