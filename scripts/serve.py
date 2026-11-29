"""Start the online prediction service."""

import argparse
import os

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-uri", default=None, help="overrides the MODEL_URI env var")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.model_uri:
        os.environ["MODEL_URI"] = args.model_uri
    uvicorn.run("rental_pricing.service:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()