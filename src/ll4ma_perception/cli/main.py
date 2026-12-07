"""``ll4ma-perception <command>``: segment files, manage weights, run the RealSense demo."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence

from . import config_cmd, realsense_cmd, segment_cmd, weights_cmd

COMMANDS = (segment_cmd, weights_cmd, realsense_cmd, config_cmd)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ll4ma-perception", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in COMMANDS:
        command.register(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return int(args.handler(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
