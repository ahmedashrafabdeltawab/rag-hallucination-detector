"""Command line: download | train | evaluate | check."""

import argparse
import sys
from pathlib import Path


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="halludetect")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="fetch the RAGTruth dataset")
    training = commands.add_parser("train", help="fine-tune ModernBERT")
    training.add_argument("--epochs", type=int, default=3)
    training.add_argument("--max-steps", type=int, help="stop early, to measure speed")
    commands.add_parser("evaluate", help="score the detector and baselines on the test split")
    commands.add_parser("judge", help="after evaluate: add a local LLM judge to the report")
    check = commands.add_parser("check", help="mark unsupported text in one answer")
    check.add_argument("source", type=Path, help="text file with the source")
    check.add_argument("answer", type=Path, help="text file with the answer")
    args = parser.parse_args()

    if args.command == "download":
        from .data import download

        download()
    elif args.command == "train":
        from .train import train

        train(epochs=args.epochs, max_steps=args.max_steps)
    elif args.command == "evaluate":
        from .evaluate import print_report, run

        print_report(run())
    elif args.command == "judge":
        from .evaluate import print_report, run_judge_step

        print_report(run_judge_step())
    else:
        from .detector import Detector

        answer = args.answer.read_text(encoding="utf-8")
        found = Detector().detect(args.source.read_text(encoding="utf-8"), answer)
        for (start, end), confidence in found:
            print(f"{confidence:.2f}  {answer[start:end]}")
        print(f"{len(found)} unsupported span(s)")


if __name__ == "__main__":
    main()
