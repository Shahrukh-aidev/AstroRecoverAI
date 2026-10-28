"""Command-line entry point for the project scaffold."""
from __future__ import annotations
import argparse
import json
from astrorecover.pipeline import run_demo


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AstroRecover AI baseline tools")
    subparsers = parser.add_subparsers(dest="command", required=True)
    demo = subparsers.add_parser("demo", help="run synthetic chunk-loss baseline")
    demo.add_argument("--loss-ratio", type=float, default=0.30,
                      help="fraction of chunks selected as lost, from 0 inclusive to 1 exclusive")
    demo.add_argument("--tile-size", type=int, default=32, help="square tile edge length in pixels")
    demo.add_argument("--seed", type=int, default=42, help="random seed")
    demo.add_argument("--output-dir", default="outputs/demo", help="where to save demo results")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "demo":
        metrics = run_demo(args.output_dir, args.loss_ratio, args.tile_size, args.seed)
        print(json.dumps(metrics, indent=2))
        if not metrics["exact_recovery"]:
            raise SystemExit("Baseline correctness check failed: recovered image differs from original.")


if __name__ == "__main__":
    main()
