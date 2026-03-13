import joblib
import pandas as pd

# --------------------------------------------------
# Load trained artifacts
# --------------------------------------------------
model = joblib.load("models/task_ranker_lgbm.pkl")
ordinal_encoder = joblib.load("models/ordinal_encoder.pkl")

# --------------------------------------------------
# Feature definitions (MUST MATCH TRAINING)
# --------------------------------------------------
CATEGORICAL_COLS = [
    "emotion",
    "task_nature",
    "social_demand"
]

ORDINAL_COLS = [
    "stress_level",
    "time_pressure",
    "emotional_sensitivity"
]

NUMERICAL_COLS = [
    "cognitive_load",
    "estimated_time"
]

FEATURE_COLS = (
    CATEGORICAL_COLS +
    ORDINAL_COLS +
    NUMERICAL_COLS
)

# --------------------------------------------------
# Prediction function
# --------------------------------------------------
def predict(df: pd.DataFrame) -> pd.Series:
    """
    df: raw dataframe from DB (strings + ints)
    returns: ranking scores
    """

    X = df[FEATURE_COLS].copy()

    # 1️⃣ Ordinal encoding (CRITICAL FIX)
    X[ORDINAL_COLS] = ordinal_encoder.transform(
        X[ORDINAL_COLS]
    )

    # 2️⃣ Cast categorical columns EXACTLY like training
    for col in CATEGORICAL_COLS:
        X[col] = X[col].astype("category")

    # 3️⃣ Final safety check (optional but recommended)
    # print(X.dtypes)

    # 4️⃣ Predict
    scores = model.predict(X)

    return scores
