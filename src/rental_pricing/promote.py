"""Stage 4 - promote: does the challenger replace the champion?

Both models are scored on the same holdout (new drop-2 listings). The champion
alias moves to the challenger only if the challenger's MAE is strictly lower.
"""

import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error

import mlflow

from .base import Stage
from .config import EXPERIMENT_NAME, MODEL_NAME, TARGET


class PromoteStage(Stage):
    name = "promote"

    def __init__(self, holdout_path: str):
        self.holdout_path = holdout_path

    def score(self, alias: str, X, y) -> tuple:
        """Load models:/rental-pricing@<alias>, return (version, MAE on the holdout)."""
        version = MlflowClient().get_model_version_by_alias(MODEL_NAME, alias).version
        model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{alias}")
        return version, mean_absolute_error(y, model.predict(X))

    def run(self) -> dict:
        holdout = pd.read_csv(self.holdout_path)
        X, y = holdout.drop(columns=[TARGET]), holdout[TARGET]

        champ_version, champ_mae = self.score("champion", X, y)
        chall_version, chall_mae = self.score("challenger", X, y)

        promoted = chall_mae < champ_mae
        if promoted:
            MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", chall_version)

        # keep a trace of the decision in MLflow
        mlflow.set_experiment(EXPERIMENT_NAME)
        with mlflow.start_run(run_name="promote"):
            mlflow.log_params({"champion_version": champ_version,
                               "challenger_version": chall_version,
                               "holdout_rows": len(holdout)})
            mlflow.log_metrics({"champion_mae": champ_mae, "challenger_mae": chall_mae,
                                "promoted": float(promoted)})

        self.log(f"champion v{champ_version} MAE={champ_mae:.2f} | "
                 f"challenger v{chall_version} MAE={chall_mae:.2f} -> "
                 + ("PROMOTED" if promoted else "kept the champion"))
        return {"champion_mae": champ_mae, "challenger_mae": chall_mae, "promoted": promoted}