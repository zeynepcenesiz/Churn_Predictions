from pathlib import Path

DATA_RAW = Path("data/raw/churn.csv")
MODEL_DIR = Path("data/processed")
REPORT_FIG_DIR = Path("reports/figures")

TARGET = "Churn"
RANDOM_STATE = 42
TEST_SIZE = 0.2


FP_COST = 1.0
FN_COST = 5.0
