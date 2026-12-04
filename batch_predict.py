"""Read pending Iris rows from SQLite and store their predictions."""
from datetime import datetime, timezone
import sqlite3
from pathlib import Path

import joblib

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "predictions.db"
MODEL_PATH = BASE_DIR / "model.joblib"


def create_tables():
    """Create the input and prediction tables if they do not exist."""
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS input_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sepal_length REAL NOT NULL,
                sepal_width REAL NOT NULL,
                petal_length REAL NOT NULL,
                petal_width REAL NOT NULL
            )"""
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY,
                prediction TEXT NOT NULL,
                prediction_timestamp TEXT NOT NULL,
                FOREIGN KEY (id) REFERENCES input_data(id)
            )"""
        )


def seed_example_data():
    """Insert a few Iris examples when the input table is empty."""
    examples = [
        (5.1, 3.5, 1.4, 0.2),
        (6.0, 2.9, 4.5, 1.5),
        (6.9, 3.1, 5.4, 2.1),
    ]
    with sqlite3.connect(DB_PATH) as connection:
        row_count = connection.execute("SELECT COUNT(*) FROM input_data").fetchone()[0]
        if row_count == 0:
            connection.executemany(
                """INSERT INTO input_data
                   (sepal_length, sepal_width, petal_length, petal_width)
                   VALUES (?, ?, ?, ?)""",
                examples,
            )


def run_batch():
    """Predict each input that does not yet have a saved prediction."""
    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    classes = artifact["classes"]

    with sqlite3.connect(DB_PATH) as connection:
        rows = connection.execute(
            """SELECT i.id, i.sepal_length, i.sepal_width,
                      i.petal_length, i.petal_width
               FROM input_data AS i
               LEFT JOIN predictions AS p ON i.id = p.id
               WHERE p.id IS NULL
               ORDER BY i.id"""
        ).fetchall()

        timestamp = datetime.now(timezone.utc).isoformat()
        for row in rows:
            input_id, *features = row
            class_index = int(model.predict([features])[0])
            connection.execute(
                """INSERT INTO predictions (id, prediction, prediction_timestamp)
                   VALUES (?, ?, ?)""",
                (input_id, classes[class_index], timestamp),
            )

    print(f"Saved {len(rows)} prediction(s).")


if __name__ == "__main__":
    create_tables()
    seed_example_data()
    run_batch()
