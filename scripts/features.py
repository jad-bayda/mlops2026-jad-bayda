"""Build the feature table from a cleaned file (to inspect the features)."""

import argparse

from rental_pricing.features import FeaturesStage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="cleaned listings CSV")
    parser.add_argument("--output", required=True, help="feature CSV to write")
    parser.add_argument("--landmarks", default="data/landmarks.csv")
    args = parser.parse_args()
    FeaturesStage(args.input, args.output, args.landmarks).run()


if __name__ == "__main__":
    main()