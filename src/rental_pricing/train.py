"""Stage 3 - train: fit a model family, log it to MLflow, register it."""
import os
import subprocess

import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit

import mlflow

from .base import Stage
from .config import EXPERIMENT_NAME, MODEL_NAME, RANDOM_STATE, TARGET
from .features import load_landmarks
from .models import get_family


def git_commit() -> str:
    """The commit of the code that trained the model (for MLflow)."""
    if os.getenv("GIT_COMMIT", "unknown") != "unknown":
        return os.environ["GIT_COMMIT"]  # inside Docker: set at build time
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


class TrainStage(Stage):
    name = "train"

    def __init__(self, train_paths: list, landmarks_path: str, family: str = "hgb",
                 alias: str | None = None, data_tag: str = "", eval_path: str | None = None,
                 params: dict | None = None):
        self.train_paths = train_paths  # one or more CLEANED files
        self.landmarks_path = landmarks_path
        self.family = family            # "hgb" or "rf"
        self.alias = alias              # "champion", "challenger" or None
        self.data_tag = data_tag        # a label for the run, e.g. "drop-1"
        self.eval_path = eval_path      # optional extra file to evaluate on (Step 4)
        self.params = params or {}

    def load_data(self) -> pd.DataFrame:
        df = pd.concat([pd.read_csv(p) for p in self.train_paths], ignore_index=True)
        # the same listing in several files: keep the most recent (last file)
        return df.drop_duplicates(subset=["listing_key"], keep="last").reset_index(drop=True)

    def run(self) -> dict:
        df = self.load_data()
        X, y = df.drop(columns=[TARGET]), df[TARGET]
        landmarks = load_landmarks(self.landmarks_path)
        family = get_family(self.family, **self.params)

        mlflow.set_experiment(EXPERIMENT_NAME)
        with mlflow.start_run(run_name=f"{self.family}-{self.data_tag}") as run:
            mlflow.set_tags({"git_commit": git_commit(), "family": self.family, "data": self.data_tag})
            mlflow.log_params({"family": self.family, "n_rows": len(df),
                               "train_files": ",".join(self.train_paths), **family.params})

            # 1) validation: 20 % of the LISTINGS the model never sees
            split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
            tr, va = next(split.split(X, y, groups=df["listing_key"]))
            val_model = family.build_pipeline(landmarks).fit(X.iloc[tr], y.iloc[tr])
            metrics = {
                "val_mae": mean_absolute_error(y.iloc[va], val_model.predict(X.iloc[va])),
                "baseline_val_mae": mean_absolute_error(
                    y.iloc[va], np.full(len(va), y.iloc[tr].median())),
            }

            # 2) final model: all the rows
            model = family.build_pipeline(landmarks).fit(X, y)
            metrics["train_mae"] = mean_absolute_error(y, model.predict(X))
            if self.eval_path:
                ev = pd.read_csv(self.eval_path)
                metrics["holdout_mae"] = mean_absolute_error(
                    ev[TARGET], model.predict(ev.drop(columns=[TARGET])))
            mlflow.log_metrics(metrics)

            # 3) log the whole pipeline and register a new version
            signature = infer_signature(X.head(), model.predict(X.head()))
            mlflow.sklearn.log_model(model, name="model", signature=signature,
                                     registered_model_name=MODEL_NAME,
                                     serialization_format="cloudpickle")
            client = MlflowClient()
            version = client.search_model_versions(
                f"name='{MODEL_NAME}' and run_id='{run.info.run_id}'")[0].version
            if self.alias:
                client.set_registered_model_alias(MODEL_NAME, self.alias, version)

        self.log(f"{self.family}: val_mae={metrics['val_mae']:.2f} "
                 f"(baseline {metrics['baseline_val_mae']:.2f}) -> {MODEL_NAME} v{version}"
                 + (f" @{self.alias}" if self.alias else ""))
        return {"run_id": run.info.run_id, "version": version, **metrics}