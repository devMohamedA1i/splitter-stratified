"""CLI for ml-splitter-stratified."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from . import __version__
from .core import stratified_kfold, stratified_split


def build_parser():
    p = argparse.ArgumentParser(
        prog="ml-splitter-stratified",
        description="Deterministic dataset splitters (demo on synthetic labels).",
    )
    p.add_argument(
        "--counts", default="spam:70,ham:30", help="label:count pairs for the demo dataset"
    )
    p.add_argument("--mode", choices=["split", "kfold"], default="split")
    p.add_argument("--test-ratio", type=float, default=0.25)
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--json", action="store_true")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        labels = []
        for pair in args.counts.split(","):
            name, _, count = pair.partition(":")
            labels += [name.strip()] * int(count)
        if args.mode == "split":
            folds = [stratified_split(labels, args.test_ratio, seed=args.seed)]
        else:
            folds = stratified_kfold(labels, args.n_splits, seed=args.seed)
        summary = [
            {
                "train": len(f["train"]),
                "test": len(f["test"]),
                "test_labels": dict(Counter(labels[i] for i in f["test"])),
            }
            for f in folds
        ]
        print(json.dumps(summary, indent=2) if args.json else summary)
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
