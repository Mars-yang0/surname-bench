"""Command-line interface for downloading, preparing, training and predicting."""

import argparse
import json
from pathlib import Path

from .audit import normalized_spelling


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def predict(run_path: Path, kind: str, name: str, top: int) -> list:
    normalized = normalized_spelling(name)
    if not normalized:
        raise ValueError("Enter at least one character")
    summary = json.loads((run_path / "metrics.json").read_text(encoding="utf-8"))
    checkpoint = run_path / summary["representatives"][kind]["checkpoint"]
    labels = summary["labels"]
    if kind == "ngram":
        import joblib
        probabilities = joblib.load(checkpoint).predict_proba([normalized])[0]
    else:
        import torch
        from .models import CharacterClassifier, ModelShape, encode
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = CharacterClassifier(kind, len(saved["vocabulary"]) + 2, len(labels), ModelShape(**saved["shape"]))
        model.load_state_dict(saved["state"])
        model.eval()
        tokens = encode(normalized, saved["vocabulary"])
        with torch.inference_mode():
            probabilities = model(tokens.unsqueeze(0), torch.tensor([len(tokens)]))[0].softmax(0).tolist()
    ranked = sorted(zip(labels, probabilities), key=lambda item: -item[1])[:top]
    return [{"label": label, "score": float(probability)} for label, probability in ranked]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("download", help="Download and verify the public reference archive")
    fetch.add_argument("--destination", type=Path, default=Path("data/raw/names"))
    prepare = commands.add_parser("prepare", help="Build training, validation and test splits")
    prepare.add_argument("--source", type=Path, default=Path("data/raw/names"))
    prepare.add_argument("--output", type=Path, default=Path("data/processed"))
    prepare.add_argument("--seed", type=int, default=42)
    run = commands.add_parser("run", help="Fit and evaluate all three model families")
    run.add_argument("--data", type=Path, default=Path("data/processed"))
    run.add_argument("--output", type=Path, default=Path("runs/course"))
    run.add_argument("--epochs", type=positive_int, default=24)
    run.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    run.add_argument("--batch-size", type=positive_int, default=256)
    run.add_argument("--threads", type=positive_int, default=2)
    inference = commands.add_parser("predict", help="Predict using a validation-selected checkpoint")
    inference.add_argument("name")
    inference.add_argument("--model", choices=("ngram", "rnn", "gru"), default="gru")
    inference.add_argument("--run", type=Path, default=Path("runs/course"))
    inference.add_argument("--top", type=positive_int, default=3)
    args = parser.parse_args()

    try:
        if args.command == "download":
            from .dataset import download
            download(args.destination)
            print(args.destination)
        elif args.command == "prepare":
            from .dataset import prepare
            print(json.dumps(prepare(args.source, args.output, args.seed), indent=2))
        elif args.command == "run":
            from .experiment import run
            if len(set(args.seeds)) != len(args.seeds):
                raise ValueError("Training seeds must be distinct")
            run(args.data, args.output, args.epochs, args.seeds, args.batch_size, args.threads)
        else:
            print(json.dumps(predict(args.run, args.model, args.name, args.top), ensure_ascii=False, indent=2))
    except (OSError, ValueError) as error:
        parser.exit(2, f"{args.command}: {error}\n")


if __name__ == "__main__":
    main()
