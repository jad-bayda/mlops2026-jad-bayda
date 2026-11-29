"""Split cleaned drop 2 into a training part and a holdout of new listings."""

import argparse

from rental_pricing.split import SplitStage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, help="drop 1 file")
    parser.add_argument("--current", required=True, help="cleaned drop 2 file")
    parser.add_argument("--train-output", required=True)
    parser.add_argument("--holdout-output", required=True)
    parser.add_argument("--holdout-fraction", type=float, default=0.5)
    args = parser.parse_args()
    SplitStage(args.reference, args.current, args.train_output, args.holdout_output,
               args.holdout_fraction).run()


if __name__ == "__main__":
    main()