"""Clean a raw listings file for training."""

import argparse

from rental_pricing.preprocess import PreprocessStage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="raw listings.csv")
    parser.add_argument("--output", required=True, help="clean CSV to write")
    args = parser.parse_args()
    PreprocessStage(args.input, args.output).run()


if __name__ == "__main__":
    main()