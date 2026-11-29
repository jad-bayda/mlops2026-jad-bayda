"""Split drop 2 into a training part and a promotion holdout.

The holdout is a random half of the listings that are NEW in drop 2 (their
listing_key is not in drop 1). That is what the hidden grading set looks like.
"""

import numpy as np
import pandas as pd

from .base import Stage
from .config import RANDOM_STATE


class SplitStage(Stage):
    name = "split"

    def __init__(self, reference_path: str, current_path: str, train_output: str,
                 holdout_output: str, holdout_fraction: float = 0.5):
        self.reference_path = reference_path  # drop 1
        self.current_path = current_path      # drop 2, cleaned
        self.train_output = train_output
        self.holdout_output = holdout_output
        self.holdout_fraction = holdout_fraction

    def run(self) -> dict:
        old_keys = set(pd.read_csv(self.reference_path)["listing_key"])
        current = pd.read_csv(self.current_path)
        new_keys = np.array(sorted(set(current["listing_key"]) - old_keys))

        rng = np.random.default_rng(RANDOM_STATE)
        n_holdout = int(round(len(new_keys) * self.holdout_fraction))
        holdout_keys = set(rng.choice(new_keys, size=n_holdout, replace=False))

        is_holdout = current["listing_key"].isin(holdout_keys)
        current[~is_holdout].to_csv(self.train_output, index=False)
        current[is_holdout].to_csv(self.holdout_output, index=False)

        summary = {"new_listings": len(new_keys), "holdout": int(is_holdout.sum()),
                   "train": int((~is_holdout).sum())}
        self.log(str(summary))
        return summary