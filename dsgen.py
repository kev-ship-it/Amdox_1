import pandas as pd
import numpy as np

# -----------------------------
# Fixed vocabularies
# -----------------------------
emotions = ["happy", "sad", "angry", "fear", "disgust", "surprised", "neutral"]
stress_levels = ["low", "medium", "high"]

task_nature = [
    "routine", "analytical", "creative",
    "strategic", "learning", "administrative"
]

social_demand = ["solo", "pair", "team", "client_facing"]
time_pressure = ["flexible", "moderate", "urgent", "critical"]
emotional_sensitivity = ["low", "medium", "high"]

# -----------------------------
# Helper
# -----------------------------
def normalize(val, min_v, max_v):
    return (val - min_v) / (max_v - min_v)

# -----------------------------
# Emotion & stress maps
# -----------------------------
EMOTION_COG_MOD = {
    "happy":  0.20,
    "surprised": 0.10,
    "neutral": 0.00,
    "sad":   -0.10,
    "fear":  -0.12,
    "angry": -0.18,
    "disgust": -0.22
}

TASK_EMOTION_COMPAT = {
    "routine": ["sad", "fear", "neutral"],
    "analytical": ["neutral", "happy"],
    "creative": ["happy", "surprised"],
    "strategic": ["neutral", "happy"],
    "learning": ["happy", "fear"],
    "administrative": ["neutral", "sad"]
}

STRESS_WEIGHT = {
    "low": 0.0,
    "medium": 0.15,
    "high": 0.35
}

# -----------------------------
# FIXED suitability logic
# (NO score collapse)
# -----------------------------
def calculate_suitability(emotion, stress, task):
    score = 0.65

    cognitive = normalize(task["cognitive_load"], 1, 5)
    duration = normalize(task["estimated_time"], 15, 180)

    # Latent human traits (hidden)
    resilience = np.random.uniform(0.75, 1.1)
    social_tolerance = np.random.uniform(0.7, 1.1)

    # Stress × cognitive
    score *= (1 - STRESS_WEIGHT[stress] * cognitive)

    # Emotion modulation
    score *= (1 + EMOTION_COG_MOD[emotion])

    # Task–emotion compatibility
    score *= 1.15 if emotion in TASK_EMOTION_COMPAT[task["task_nature"]] else 0.9

    # Social demand damping
    if task["social_demand"] in ["team", "client_facing"]:
        score *= social_tolerance
        if emotion in ["sad", "angry", "fear", "disgust"]:
            score *= 0.8

    # Emotional sensitivity
    if task["emotional_sensitivity"] == "high" and emotion in ["sad", "fear", "angry"]:
        score *= 0.75

    # Duration fatigue
    score *= (1 - 0.25 * duration)

    # Resilience trait
    score *= resilience

    # Stronger noise (human unpredictability)
    score += np.random.normal(0, 0.08)

    return float(np.clip(score, 0.05, 1.0))

# -----------------------------
# Dataset generation
# -----------------------------
rows = []
NUM_BASE_TASKS = 500

task_id = 0

for _ in range(NUM_BASE_TASKS):
    task_id += 1

    base_task = {
        "task_id": task_id,  # ✅ ADDED
        "cognitive_load": np.random.randint(1, 6),
        "task_nature": np.random.choice(task_nature),
        "social_demand": np.random.choice(social_demand),
        "time_pressure": np.random.choice(time_pressure),
        "emotional_sensitivity": np.random.choice(emotional_sensitivity),
        "estimated_time": np.random.randint(15, 181)
    }

    for emotion in emotions:
        for stress in stress_levels:
            row = base_task.copy()
            row["emotion"] = emotion
            row["stress_level"] = stress
            row["suitability_score"] = calculate_suitability(emotion, stress, row)
            rows.append(row)

df = pd.DataFrame(rows)
df.to_csv("task_ranking_dataset.csv", index=False)

print("✅ Dataset generated with task_id")
print(df.head())
