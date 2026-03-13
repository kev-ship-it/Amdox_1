import pandas as pd
from app.db import get_connection

REQUIRED_COLS = [
    "task_id",
    "cognitive_load",
    "task_nature",
    "social_demand",
    "time_pressure",
    "emotional_sensitivity",
    "estimated_time"
]

def fetch_pending_tasks():
    conn = get_connection()

    query = """
    SELECT
        task_id,
        cognitive_load,
        task_nature,
        social_demand,
        time_pressure,
        emotional_sensitivity,
        estimated_time
    FROM tasks
    WHERE status = 'pending'
    """

    df = pd.read_sql(query, conn)
    conn.close()
    return df
