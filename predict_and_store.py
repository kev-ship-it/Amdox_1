import pandas as pd
import joblib
from sqlalchemy import text

from db import engine

# --------------------------------------------------
# Load ML artifacts
# --------------------------------------------------
model = joblib.load("task_ranker_lgbm.pkl")
encoder = joblib.load("ordinal_encoder.pkl")

# --------------------------------------------------
# Feature definitions (MUST match training)
# --------------------------------------------------
categorical_cols = ["emotion", "task_nature", "social_demand"]

ordinal_cols = {
    "stress_level": ["low", "medium", "high"],
    "time_pressure": ["flexible", "moderate", "urgent", "critical"],
    "emotional_sensitivity": ["low", "medium", "high"]
}

numerical_cols = ["cognitive_load", "estimated_time"]

FEATURES = categorical_cols + list(ordinal_cols.keys()) + numerical_cols

# --------------------------------------------------
# 1. Fetch pending tasks
# --------------------------------------------------
query = """
SELECT
    id,
    task_id,
    cognitive_load,
    task_nature,
    social_demand,
    time_pressure,
    emotional_sensitivity,
    estimated_time,
    emotion,
    stress_level
FROM tasks
WHERE status = 'pending'
"""

df = pd.read_sql(query, engine)

if df.empty:
    print("✅ No pending tasks found")
    exit()

# --------------------------------------------------
# 2. Preprocess
# --------------------------------------------------
df[list(ordinal_cols.keys())] = encoder.transform(
    df[list(ordinal_cols.keys())]
)

for col in categorical_cols:
    df[col] = df[col].astype("category")

X = df[FEATURES]

# --------------------------------------------------
# 3. Predict ranking scores
# --------------------------------------------------
df["rank_score"] = model.predict(X, num_iteration=model.best_iteration)

# Rank within each task_id
df["rank_position"] = (
    df.groupby("task_id")["rank_score"]
      .rank(method="dense", ascending=False)
      .astype(int)
)

# --------------------------------------------------
# 4. Store rankings
# --------------------------------------------------
df_to_store = df[
    ["task_id", "emotion", "stress_level", "rank_score", "rank_position"]
]

df_to_store.to_sql(
    "task_rankings",
    engine,
    if_exists="append",
    index=False
)

# --------------------------------------------------
# 5. Mark tasks as processed
# --------------------------------------------------
task_ids = tuple(df["id"].tolist())

with engine.begin() as conn:
    conn.execute(
        text("UPDATE tasks SET status = 'ranked' WHERE id IN :ids"),
        {"ids": task_ids}
    )

print("✅ Tasks ranked and stored successfully")
