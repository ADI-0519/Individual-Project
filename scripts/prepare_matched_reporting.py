"""Prepare/replay matched reporting inputs and review ledgers; never run inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from latent_probes.matched_reporting_packet import (
    build_packet,
    check_distribution,
    check_review,
    show_prefix,
    verify_packet,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("build", "verify", "show", "check-review", "check-sdist"))
    parser.add_argument("--packet", required=True, type=Path)
    parser.add_argument("--prefix", help="Exact development prefix ID, for show only")
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--review-kind", choices=("source", "prompt"))
    parser.add_argument("--dist-dir", type=Path)
    args = parser.parse_args(argv)
    if args.phase == "show" and args.prefix is None:
        parser.error("show requires --prefix")
    if args.phase == "check-review" and (args.ledger is None or args.review_kind is None):
        parser.error("check-review requires --ledger and --review-kind source|prompt")
    if args.phase == "check-sdist" and args.dist_dir is None:
        parser.error("check-sdist requires --dist-dir")
    if args.phase == "build":
        build_packet(args.packet)
        result = verify_packet(args.packet)
    elif args.phase == "show":
        result = show_prefix(args.packet, args.prefix)
    elif args.phase == "check-review":
        result = check_review(args.packet, args.ledger, review_kind=args.review_kind)
    elif args.phase == "check-sdist":
        result = check_distribution(args.packet, args.dist_dir)
    else:
        result = verify_packet(args.packet)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
