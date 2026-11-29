"""Score a whole CSV file: writes row_id,prediction (one row per input row)."""

import argparse

from rental_pricing.scoring import DEFAULT_MODEL_URI, BatchScoreStage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="CSV file to score")
    parser.add_argument("--output", required=True, help="CSV file to write")
    parser.add_argument("--model-uri", default=DEFAULT_MODEL_URI,
                        help=f"model to load (default: {DEFAULT_MODEL_URI})")
    args = parser.parse_args()
    BatchScoreStage(args.input, args.output, args.model_uri).run()


if __name__ == "__main__":
    main()