
import sqlite3
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "maintenance_tasks.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_tasks_table():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS maintenance_tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                machine_id TEXT NOT NULL,
                task_title TEXT NOT NULL,
                description TEXT,
                priority TEXT NOT NULL,
                assigned_to TEXT,
                due_date TEXT,
                status TEXT NOT NULL DEFAULT 'Pending',
                created_at TEXT NOT NULL
            )
        """)


def create_task(
    machine_id,
    task_title,
    description,
    priority,
    assigned_to,
    due_date,
):
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO maintenance_tasks (
                machine_id, task_title, description, priority,
                assigned_to, due_date, status, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, 'Pending', ?)
        """, (
            machine_id,
            task_title,
            description,
            priority,
            assigned_to,
            due_date,
            datetime.now().astimezone().isoformat(timespec="seconds"),
        ))


def get_all_tasks():
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT * FROM maintenance_tasks
            ORDER BY
                CASE priority
                    WHEN 'High' THEN 1
                    WHEN 'Medium' THEN 2
                    ELSE 3
                END,
                id DESC
        """).fetchall()

    return [dict(row) for row in rows]


def update_task_status(task_id, status):
    with get_connection() as conn:
        conn.execute("""
            UPDATE maintenance_tasks
            SET status = ?
            WHERE id = ?
        """, (status, task_id))


def delete_task(task_id):
    with get_connection() as conn:
        conn.execute(
            "DELETE FROM maintenance_tasks WHERE id = ?",
            (task_id,),
        )


initialize_tasks_table()