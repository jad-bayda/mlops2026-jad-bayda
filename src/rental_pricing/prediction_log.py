"""Prediction logging, shared by batch scoring and the service.

Two backends behind one interface (PredictionLogger):
  FileLogger     -> logs/<run-id>/predictions.csv        (laptop)
  DatabaseLogger -> table "predictions" in database "monitoring" (Compose stack)
Choose with the env var PREDICTION_LOG = "file" (default) or "db".
Nothing is overwritten: every prediction appends one row.
"""

import csv
import json
import os
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path

COLUMNS = ["logged_at", "inputs", "prediction", "model_name", "model_version",
           "model_alias", "latency_ms"]


def new_run_id() -> str:
    """One batch job or one start of the service = one run, named by its start time."""
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def make_record(inputs: dict, prediction: float, model_info: dict, latency_ms: float) -> dict:
    return {
        "logged_at": datetime.now(UTC).isoformat(),
        "inputs": json.dumps(inputs, default=str),
        "prediction": float(prediction),
        "model_name": model_info["model_name"],
        "model_version": model_info["model_version"],  # None for a local folder
        "model_alias": model_info["model_alias"],      # None for a local folder
        "latency_ms": float(latency_ms),
    }


class PredictionLogger(ABC):
    @abstractmethod
    def write(self, records: list) -> None:
        """Append the records to the log."""


class FileLogger(PredictionLogger):
    def __init__(self, run_id: str, root: str = "logs"):
        self.path = Path(root) / run_id / "predictions.csv"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, records: list) -> None:
        new_file = not self.path.exists()
        with self.path.open("a", newline="", encoding="utf-8") as f:  # "a" = append
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            if new_file:
                writer.writeheader()
            writer.writerows(records)


class DatabaseLogger(PredictionLogger):
    CREATE_TABLE = """
        CREATE TABLE IF NOT EXISTS predictions (
            id            BIGSERIAL PRIMARY KEY,
            logged_at     TIMESTAMPTZ NOT NULL,
            inputs        JSONB NOT NULL,
            prediction    DOUBLE PRECISION NOT NULL,
            model_name    TEXT NOT NULL,
            model_version TEXT,
            model_alias   TEXT,
            latency_ms    DOUBLE PRECISION NOT NULL
        )"""
    INSERT = """
        INSERT INTO predictions (logged_at, inputs, prediction, model_name,
                                 model_version, model_alias, latency_ms)
        VALUES (:logged_at, CAST(:inputs AS JSONB), :prediction, :model_name,
                :model_version, :model_alias, :latency_ms)"""

    def __init__(self, url: str):
        from sqlalchemy import create_engine, text

        self.text = text
        self.create_database_if_missing(url)
        self.engine = create_engine(url)
        with self.engine.begin() as conn:
            conn.execute(text(self.CREATE_TABLE))

    @staticmethod
    def create_database_if_missing(url: str) -> None:
        """CREATE DATABASE monitoring, if it does not exist yet."""
        from sqlalchemy import create_engine, text
        from sqlalchemy.engine import make_url

        target = make_url(url)
        admin = create_engine(target.set(database="postgres"), isolation_level="AUTOCOMMIT")
        with admin.connect() as conn:
            exists = conn.execute(text("SELECT 1 FROM pg_database WHERE datname = :d"),
                                  {"d": target.database}).scalar()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{target.database}"'))
        admin.dispose()

    def write(self, records: list) -> None:
        with self.engine.begin() as conn:
            conn.execute(self.text(self.INSERT), records)


def get_logger(run_id: str) -> PredictionLogger:
    if os.getenv("PREDICTION_LOG", "file") == "db":
        return DatabaseLogger(os.environ["MONITORING_DB_URL"])
    return FileLogger(run_id, os.getenv("LOG_DIR", "logs"))