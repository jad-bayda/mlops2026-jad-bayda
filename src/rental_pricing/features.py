"""Stage 2 - features: turn cleaned listings into numbers for the model.

FeatureBuilder is a scikit-learn transformer:
  fit()       learns the categories from the TRAINING data (room types, areas...)
  transform() builds the same columns for ANY input, even a single listing.
"""

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .base import Stage
from .preprocess import RowCleaner

REFERENCE_DATE = pd.Timestamp("2010-01-01")
RESPONSE_ORDER = {
    "within an hour": 0.0,
    "within a few hours": 1.0,
    "within a day": 2.0,
    "a few days or more": 3.0,
}
NUMERIC_COLS = [
    "pos_x", "pos_y", "guests", "bedrooms", "beds", "rating", "reviews_total",
    "reviews_last_year", "min_nights", "max_nights", "avail_30", "avail_365",
    "host_listings", "rating_location", "rating_value", "rating_clean",
    "host_superhost", "instant_book",
]


def load_landmarks(path: str) -> dict:
    """landmarks.csv -> {"centre": (x, y), "airport": (x, y), ...}"""
    lm = pd.read_csv(path)
    return {row.name: (float(row.pos_x), float(row.pos_y)) for row in lm.itertuples(index=False)}


def parse_bath(desc) -> tuple:
    """'1.5 shared baths' -> (1.5, shared=1.0, private=0.0). Missing -> NaN."""
    if not isinstance(desc, str):
        return np.nan, np.nan, np.nan
    shared = 1.0 if "shared" in desc else 0.0
    private = 1.0 if "private" in desc else 0.0
    if "half-bath" in desc:
        return 0.5, shared, private
    number = re.search(r"\d+(\.\d+)?", desc)
    return (float(number.group()) if number else np.nan), shared, private


def one_hot(values: pd.Series, category) -> pd.Series:
    """1.0 where values == category, else 0.0 (missing -> 0.0)."""
    return values.eq(category).fillna(False).astype(float)


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Cleaned listings -> a table of numbers."""

    def __init__(self, landmarks: dict | None = None, min_count: int = 20):
        self.landmarks = landmarks
        self.min_count = min_count

    def fit(self, X, y=None):
        df = pd.DataFrame(X)
        # learn the categories from the training data only
        self.rooms_ = sorted(df["room"].dropna().unique())
        counts = df["property"].value_counts()
        self.properties_ = sorted(counts[counts >= self.min_count].index)  # rare ones -> "other"
        self.areas_ = sorted(df["area_code"].dropna().unique())
        amenities = df["amenities"].dropna().str.split("|").explode().str.strip()
        self.amenities_ = sorted(amenities.unique())
        return self

    def transform(self, X) -> pd.DataFrame:
        df = pd.DataFrame(X).reset_index(drop=True)
        f = pd.DataFrame(index=df.index)

        # 1. numbers that are already numbers
        for col in NUMERIC_COLS:
            f[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

        # 2. categories -> one-hot (a category never seen in training -> all zeros)
        for v in self.rooms_:
            f[f"room={v}"] = one_hot(df["room"], v)
        for v in self.properties_:
            f[f"property={v}"] = one_hot(df["property"], v)
        known = df["property"].isin(self.properties_).fillna(False)
        f["property=other"] = (~known & df["property"].notna()).astype(float)
        for v in self.areas_:
            f[f"area={v}"] = one_hot(df["area_code"], v)

        # 3. response time has an order -> 0, 1, 2, 3
        f["host_response"] = df["host_response"].map(RESPONSE_ORDER).astype(float)

        # 4. bathrooms
        bath = pd.DataFrame(df["bath_desc"].map(parse_bath).tolist(), index=df.index,
                            columns=["baths", "bath_shared", "bath_private"])
        f = pd.concat([f, bath.astype(float)], axis=1)

        # 5. amenities -> one column each + how many
        def to_set(s):
            return {a.strip() for a in s.split("|")} if isinstance(s, str) else None

        sets = df["amenities"].map(to_set)
        for a in self.amenities_:
            f[f"amenity={a}"] = sets.map(lambda s, a=a: np.nan if s is None else float(a in s))
        f["n_amenities"] = sets.map(lambda s: np.nan if s is None else float(len(s)))

        # 6. dates -> days since 2010, and how long the listing has had reviews
        for col in ["host_start", "first_review", "last_review"]:
            d = pd.to_datetime(df[col], errors="coerce")
            f[f"{col}_days"] = (d - REFERENCE_DATE).dt.days.astype(float)
        f["review_span_days"] = f["last_review_days"] - f["first_review_days"]

        # 7. location -> distance to every landmark, in km
        for name, (lx, ly) in (self.landmarks or {}).items():
            f[f"dist_{name}"] = np.hypot(f["pos_x"] - lx, f["pos_y"] - ly) / 1000

        # 8. ratios
        f["guests_per_bedroom"] = f["guests"] / f["bedrooms"].replace(0, np.nan)
        f["beds_per_guest"] = f["beds"] / f["guests"]
        return f


class FeaturesStage(Stage):
    """Write the feature table of a cleaned file, to inspect the features."""

    name = "features"

    def __init__(self, input_path: str, output_path: str, landmarks_path: str):
        self.input_path = input_path
        self.output_path = output_path
        self.landmarks_path = landmarks_path

    def run(self) -> dict:
        df = RowCleaner().transform(pd.read_csv(self.input_path))
        builder = FeatureBuilder(load_landmarks(self.landmarks_path)).fit(df)
        features = builder.transform(df)
        features["nightly_price"] = df["nightly_price"].values
        features.to_csv(self.output_path, index=False)
        summary = {"rows": features.shape[0], "columns": features.shape[1]}
        self.log(f"{summary} -> {self.output_path}")
        return summary