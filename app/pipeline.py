from app.fetch import fetch_pending_tasks
from app.predict import predict

def run_pipeline(state):
    tasks = fetch_pending_tasks()

    # Inject user context
    tasks["stress_level"] = state.stress_level
    tasks["emotion"] = state.emotion

    # Predict
    tasks["score"] = predict(tasks)

    # Rank
    tasks = tasks.sort_values("score", ascending=False)

    return tasks.to_dict(orient="records")
