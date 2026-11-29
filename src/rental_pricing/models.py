"""Model families. Every family goes through the same interface.

A family only says how to build its estimator. build_pipeline() puts it in the
same Pipeline for everyone: RowCleaner -> FeatureBuilder -> estimator.
"""

from abc import ABC, abstractmethod

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline

from .config import RANDOM_STATE
from .features import FeatureBuilder
from .preprocess import RowCleaner


class ModelFamily(ABC):
    name: str = "family"
    default_params: dict = {}

    def __init__(self, **params):
        self.params = {**self.default_params, **params}

    @abstractmethod
    def build_estimator(self):
        """Return an unfitted scikit-learn regressor."""

    def build_pipeline(self, landmarks: dict) -> Pipeline:
        # learn log1p(price), predict expm1(...) -> back to credits
        model = TransformedTargetRegressor(
            regressor=self.build_estimator(), func=np.log1p, inverse_func=np.expm1
        )
        return Pipeline([
            ("clean", RowCleaner()),
            ("features", FeatureBuilder(landmarks=landmarks)),
            ("model", model),
        ])


class GradientBoostingFamily(ModelFamily):
    name = "hgb"
    default_params = {
        "loss": "absolute_error",  # we are graded on MAE
        "learning_rate": 0.03,
        "max_iter": 1200,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 10,
        "l2_regularization": 1.0,
    }

    def build_estimator(self):
        return HistGradientBoostingRegressor(random_state=RANDOM_STATE, **self.params)


class RandomForestFamily(ModelFamily):
    name = "rf"
    default_params = {"n_estimators": 400, "min_samples_leaf": 2, "max_features": 0.4}

    def build_estimator(self):
        # random forest cannot use NaN everywhere: fill with the median first
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, **self.params),
        )


FAMILIES = {family.name: family for family in (GradientBoostingFamily, RandomForestFamily)}


def get_family(name: str, **params) -> ModelFamily:
    if name not in FAMILIES:
        raise ValueError(f"unknown family {name!r}, choose from {sorted(FAMILIES)}")
    return FAMILIES[name](**params)