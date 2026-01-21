import pandas as pd
import matplotlib.pyplot as plt
from .config import MODEL_DIR

def main():
    df = pd.read_csv(MODEL_DIR / "threshold_results_test.csv")

    plt.figure()
    plt.plot(df["threshold"], df["cost"])
    plt.xlabel("Threshold")
    plt.ylabel("Business cost (FP=1, FN=5)")
    plt.title("Cost vs decision threshold (test set)")
    plt.show()

if __name__ == "__main__":
    main()
