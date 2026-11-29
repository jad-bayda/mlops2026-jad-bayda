"""Stage 5 - batch scoring, and the model loader shared with the service."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import mlflow

from .base import Stage
from .config import MODEL_NAME
from .prediction_log import get_logger, make_record, new_run_id

DEFAULT_MODEL_URI = f"models:/{MODEL_NAME}@champion"


def model_info(model_uri: str) -> dict:
    """Name, version and alias of the model behind a URI (for the prediction log).

    models:/rental-pricing@champion -> version from the registry, alias "champion"
    release/model (a local folder)  -> our model name, no version, no alias
    """
    info = {"model_name": MODEL_NAME, "model_version": None, "model_alias": None}
    if model_uri.startswith("models:/") and "@" in model_uri:
        from mlflow.tracking import MlflowClient

        name, alias = model_uri.removeprefix("models:/").split("@", 1)
        version = MlflowClient().get_model_version_by_alias(name, alias).version
        info.update(model_name=name, model_version=str(version), model_alias=alias)
    return info


class Predictor:
    """A loaded model. Always returns one price per input row."""

    def __init__(self, model_uri: str = DEFAULT_MODEL_URI):
        if not model_uri.startswith("models:/") and not Path(model_uri, "MLmodel").exists():
            raise FileNotFoundError(f"no MLmodel file in {model_uri!r}")
        self.info = model_info(model_uri)
        self.model = mlflow.sklearn.load_model(model_uri)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        prices = np.asarray(self.model.predict(df), dtype=float)
        # safety net: never return NaN or a negative price
        fallback = np.nanmedian(prices) if np.isfinite(prices).any() else 100.0
        prices = np.where(np.isfinite(prices), prices, fallback)
        return np.clip(prices, 1.0, None)


class BatchScoreStage(Stage):
    name = "batch_score"

    def __init__(self, input_path: str, output_path: str, model_uri: str = DEFAULT_MODEL_URI):
        self.input_path = input_path
        self.output_path = output_path
        self.model_uri = model_uri

    def run(self) -> dict:
        start = time.perf_counter()
        predictor = Predictor(self.model_uri)
        raw = pd.read_csv(self.input_path)
        prices = predictor.predict(raw)

        # one output row per input row: duplicates and dirty rows included
        out = pd.DataFrame({"row_id": raw["row_id"], "prediction": prices.round(2)})
        Path(self.output_path).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(self.output_path, index=False)

        # latency = time of the whole job / number of rows
        latency_ms = (time.perf_counter() - start) * 1000 / max(len(raw), 1)
        inputs = json.loads(raw.to_json(orient="records"))  # NaN -> null
        records = [make_record(row, p, predictor.info, latency_ms)
                   for row, p in zip(inputs, prices, strict=True)]
        get_logger(new_run_id()).write(records)

        summary = {"rows": len(out), "latency_ms": round(latency_ms, 2), **predictor.info}
        self.log(f"{summary} -> {self.output_path}")
        return summary