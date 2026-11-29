"""Train a model family, log it to MLflow and register it."""

import argparse
import json

from rental_pricing.models import FAMILIES
from rental_pricing.train import TrainStage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", required=True, help="one or more cleaned CSV files")
    parser.add_argument("--family", choices=sorted(FAMILIES), default="hgb")
    parser.add_argument("--alias", choices=["champion", "challenger"], default=None)
    parser.add_argument("--data-tag", default="", help="label for the run, e.g. drop-1")
    parser.add_argument("--eval", default=None, help="optional file to evaluate on")
    parser.add_argument("--params", default="{}", help='JSON, e.g. \'{"max_iter": 500}\'')
    parser.add_argument("--landmarks", default="data/landmarks.csv")
    args = parser.parse_args()
    TrainStage(args.train, args.landmarks, args.family, args.alias, args.data_tag,
               args.eval, json.loads(args.params)).run()


if __name__ == "__main__":
    main()