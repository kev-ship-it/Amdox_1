import joblib

encoder = joblib.load("models/ordinal_encoder.pkl")

categorical_cols = [
    "emotion",
    "task_nature",
    "social_demand"
]

ordinal_cols = [
    "stress_level",
    "time_pressure",
    "emotional_sensitivity"
]

numerical_cols = [
    "cognitive_load",
    "estimated_time"
]

FEATURES = categorical_cols + ordinal_cols + numerical_cols

def preprocess(df):
    df = df.copy()

    # Ordinal encoding
    df[ordinal_cols] = encoder.transform(df[ordinal_cols])

    # Cast categorical for LightGBM
    for col in categorical_cols:
        df[col] = df[col].astype("category")

    return df[FEATURES]
