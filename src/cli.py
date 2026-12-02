"""Command line interface for the diagnostic pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cancer-risk", description="Breast cancer diagnostic pipeline")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train and evaluate the diagnostic model")
    train.add_argument("--test-size", type=float, default=0.2)
    train.add_argument("--cv-folds", type=int, default=5)
    train.add_argument("--threshold", type=float, default=0.5)
    train.add_argument("--no-importance", action="store_true")
    serve = commands.add_parser("serve", help="Start the prediction API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    predict = commands.add_parser("predict", help="Predict from a JSON file")
    predict.add_argument("--input", required=True)
    predict.add_argument("--threshold", type=float, default=None)
    commands.add_parser("info", help="Show model metadata")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        from .train import train_pipeline

        train_pipeline(
            test_size=args.test_size,
            cv_folds=args.cv_folds,
            threshold=args.threshold,
            run_importance=not args.no_importance,
        )
        return 0
    if args.command == "serve":
        import uvicorn

        uvicorn.run("src.api:app", host=args.host, port=args.port, reload=False)
        return 0
    if args.command == "info":
        from .predict import ModelNotFoundError, load_predictor

        try:
            print(json.dumps(load_predictor().info(), indent=2))
        except ModelNotFoundError as error:
            print(str(error), file=sys.stderr)
            return 1
        return 0
    if args.command == "predict":
        from .predict import load_predictor

        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "rows" in payload:
            rows = payload["rows"]
        elif isinstance(payload, dict) and "features" in payload:
            rows = [payload["features"]]
        else:
            rows = [payload]
        print(json.dumps(load_predictor().predict(rows, args.threshold), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
