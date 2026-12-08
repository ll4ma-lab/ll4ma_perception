"""``ll4ma-perception weights``: list, download and hash model weights."""

from __future__ import annotations

import argparse

from ..weights.registry import REGISTRY
from ..weights.store import WeightStore, sha256_of

DEFAULT_SET = (
    "quber",
    "lmffnet",
    "sam_vit_h",
    "sam2.1_hiera_base_plus",
    "fastsam_x",
    "ffs_23-36-37",
)


def register(subparsers) -> None:
    parser = subparsers.add_parser("weights", help="list / download / hash model weights")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="show known weights").set_defaults(handler=run_list)
    download = actions.add_parser(
        "download", help=f"fetch weights (default: {', '.join(DEFAULT_SET)})"
    )
    download.add_argument("names", nargs="*", help="weight names (see `weights list`)")
    download.add_argument("--all", action="store_true", help="every known weight file")
    download.set_defaults(handler=run_download)
    hash_ = actions.add_parser("hash", help="print a file's sha256 (to pin it in the registry)")
    hash_.add_argument("path")
    hash_.set_defaults(handler=run_hash)


def run_list(args: argparse.Namespace) -> int:
    store = WeightStore()
    print(f"{'name':22s} {'on disk':8s} {'checksum':10s} {'local name':40s} source")
    for spec in REGISTRY.values():
        on_disk = "yes" if store.available(spec.name) else "no"
        pinned = "pinned" if spec.sha256 else "none"
        print(
            f"{spec.name:22s} {on_disk:8s} {pinned:10s} {spec.source.local_name:40s} "
            f"{spec.source.describe()}"
        )
    return 0


def run_download(args: argparse.Namespace) -> int:
    names = list(REGISTRY) if args.all else (args.names or list(DEFAULT_SET))
    store = WeightStore()
    for name, path in store.download(names).items():
        print(f"{name:22s} {path}")
    return 0


def run_hash(args: argparse.Namespace) -> int:
    print(sha256_of(args.path))
    return 0
