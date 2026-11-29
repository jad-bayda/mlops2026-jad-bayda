"""Move @champion to @challenger if the challenger has a lower holdout MAE."""

import argparse

from rental_pricing.promote import PromoteStage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", required=True, help="cleaned holdout CSV")
    args = parser.parse_args()
    PromoteStage(args.holdout).run()


if __name__ == "__main__":
    main()