import sqlite3
import os
from datetime import datetime

# Database location
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DB_PATH = os.path.join(
    BASE_DIR,
    "data",
    "predictions.db"
)

# Ensure the data folder exists
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)


def get_connection():
    """Create a connection to the SQLite database."""
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def init_database():
    """Create the prediction history table if necessary."""
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                machine_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                machine_type TEXT,
                air_temperature REAL,
                process_temperature REAL,
                rotational_speed REAL,
                torque REAL,
                tool_wear REAL,
                failure_probability REAL,
                prediction INTEGER,
                risk_level TEXT,
                health_score REAL
            )
        """)


def save_prediction(record):
    """Save one prediction record to the database."""
    columns = [
        "machine_id",
        "timestamp",
        "machine_type",
        "air_temperature",
        "process_temperature",
        "rotational_speed",
        "torque",
        "tool_wear",
        "failure_probability",
        "prediction",
        "risk_level",
        "health_score",
    ]

    values = [record.get(column) for column in columns]

    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO predictions (
                machine_id,
                timestamp,
                machine_type,
                air_temperature,
                process_temperature,
                rotational_speed,
                torque,
                tool_wear,
                failure_probability,
                prediction,
                risk_level,
                health_score
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            values,
        )


def get_prediction_history(machine_id=None):
    """Retrieve prediction history, optionally for one machine."""
    with get_connection() as conn:
        if machine_id:
            rows = conn.execute(
                """
                SELECT * FROM predictions
                WHERE machine_id = ?
                ORDER BY id DESC
                """,
                (machine_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM predictions
                ORDER BY id DESC
                """
            ).fetchall()

    return [dict(row) for row in rows]


def clear_prediction_history():
    """Delete all prediction history records."""
    with get_connection() as conn:
        conn.execute("DELETE FROM predictions")


# Initialize the database when the module is imported.
init_database()
