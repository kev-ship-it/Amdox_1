import pandas as pd
import joblib
import lightgbm as lgb

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OrdinalEncoder

# --------------------------------------------------
# Load dataset
# --------------------------------------------------
df = pd.read_csv("task_ranking_dataset.csv")

# --------------------------------------------------
# Convert suitability_score to integer ranks for LambdaMART
# --------------------------------------------------
df["suitability_score_rank"] = df.groupby("task_id")["suitability_score"] \
                                 .rank(method="dense", ascending=True) - 1
df["suitability_score_rank"] = df["suitability_score_rank"].astype(int)

TARGET = "suitability_score_rank"

# --------------------------------------------------
# Group-aware train-test split (by task_id)
# --------------------------------------------------
groups = df["task_id"]

gss = GroupShuffleSplit(test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(df, groups=groups))

train_df = df.iloc[train_idx].copy()
test_df = df.iloc[test_idx].copy()

# --------------------------------------------------
# Feature definitions
# --------------------------------------------------
categorical_cols = [
    "emotion",
    "task_nature",
    "social_demand"
]

ordinal_cols = {
    "stress_level": ["low", "medium", "high"],
    "time_pressure": ["flexible", "moderate", "urgent", "critical"],
    "emotional_sensitivity": ["low", "medium", "high"]
}

numerical_cols = [
    "cognitive_load",
    "estimated_time"
]

# --------------------------------------------------
# Ordinal encoding
# --------------------------------------------------
encoder = OrdinalEncoder(
    categories=[ordinal_cols[col] for col in ordinal_cols]
)

train_df[list(ordinal_cols.keys())] = encoder.fit_transform(
    train_df[list(ordinal_cols.keys())]
)
test_df[list(ordinal_cols.keys())] = encoder.transform(
    test_df[list(ordinal_cols.keys())]
)

# --------------------------------------------------
# Cast categorical columns (LightGBM-native)
# --------------------------------------------------
for col in categorical_cols:
    train_df[col] = train_df[col].astype("category")
    test_df[col] = test_df[col].astype("category")

# --------------------------------------------------
# Prepare features
# --------------------------------------------------
FEATURES = categorical_cols + list(ordinal_cols.keys()) + numerical_cols

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]

# --------------------------------------------------
# Group sizes (required for LambdaMART)
# --------------------------------------------------
train_group = train_df.groupby("task_id").size().values
test_group = test_df.groupby("task_id").size().values

# --------------------------------------------------
# LightGBM datasets
# --------------------------------------------------
lgb_train = lgb.Dataset(
    X_train,
    y_train,
    group=train_group,
    categorical_feature=categorical_cols,
    free_raw_data=False
)

lgb_test = lgb.Dataset(
    X_test,
    y_test,
    group=test_group,
    categorical_feature=categorical_cols,
    reference=lgb_train,
    free_raw_data=False
)

# --------------------------------------------------
# LambdaMART parameters
# --------------------------------------------------
params = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "ndcg_eval_at": [1, 3, 5],
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 30,
    "feature_fraction": 0.85,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbosity": -1,
    "seed": 42
}

# --------------------------------------------------
# Train model
# --------------------------------------------------
model = lgb.train(
    params,
    lgb_train,
    num_boost_round=300,
    valid_sets=[lgb_train, lgb_test],
    valid_names=["train", "valid"],
    callbacks=[
        lgb.early_stopping(stopping_rounds=30),
        lgb.log_evaluation(period=25)
    ]
)

# --------------------------------------------------
# Save artifacts
# --------------------------------------------------
joblib.dump(model, "models/task_ranker_lgbm.pkl")
joblib.dump(encoder, "models/ordinal_encoder.pkl")

print("✅ LambdaMART task ranker trained and saved successfully")
