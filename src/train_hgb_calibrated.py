import pandas as pd
from pathlib import Path
from joblib import dump

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV

from .config import DATA_RAW, MODEL_DIR, TARGET, RANDOM_STATE, TEST_SIZE

def load_and_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Drop identifier
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # TotalCharges sometimes has blanks -> convert to numeric (blanks -> NaN)
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    return df

def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cat_cols = [c for c in X.columns if X[c].dtype == "object"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        # No scaler needed for tree-based models
    ])

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop",
    )

def main():
    df = load_and_clean(DATA_RAW)

    y = df[TARGET].astype(str).str.lower().map({"yes": 1, "no": 0})
    if y.isna().any():
        raise ValueError("Target mapping failed. Expected Churn values: Yes/No.")

    X = df.drop(columns=[TARGET])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    preprocessor = make_preprocessor(X_train)

    base = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_depth=6,
        max_iter=400,
        random_state=RANDOM_STATE
    )

    # Calibrate probabilities for better thresholding decisions
    model = CalibratedClassifierCV(base, method="isotonic", cv=3)

    clf = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", model),
    ])

    clf.fit(X_train, y_train)

    proba = clf.predict_proba(X_test)[:, 1]
    roc = roc_auc_score(y_test, proba)
    pr = average_precision_score(y_test, proba)

    print(f"ROC-AUC: {roc:.4f}")
    print(f"PR-AUC : {pr:.4f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODEL_DIR / "hgb_calibrated.joblib"
    dump(clf, out_path)
    print(f"Saved model -> {out_path}")

if __name__ == "__main__":
    main()
