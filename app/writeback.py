from datetime import datetime
from app.db import get_connection

def write_results(df):
    conn = get_connection()
    cur = conn.cursor()
    now = datetime.now()

    for _, row in df.iterrows():
        # Update tasks table
        cur.execute("""
            UPDATE tasks
            SET prediction = %s,
                predicted_at = %s
            WHERE id = %s
        """, (
            float(row["rank_score"]),
            now,
            int(row["id"])
        ))

        # Insert into task_rankings
        cur.execute("""
            INSERT INTO task_rankings (
                task_id,
                emotion,
                stress_level,
                rank_score,
                rank_position,
                predicted_at
            )
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (
            int(row["task_id"]),
            row["emotion"],
            row["stress_level"],
            float(row["rank_score"]),
            int(row["rank_position"]),
            now
        ))

    conn.commit()
    cur.close()
    conn.close()
