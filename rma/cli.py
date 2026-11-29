"""Minimal `rma` entry point: only the `reduce` subcommand (Lean proof reduction)."""
from __future__ import annotations

import argparse
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rma", description="RMA reduce: compiler-guided Lean proof reduction.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    from .reduction.cli import register as register_reduce
    register_reduce(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)
