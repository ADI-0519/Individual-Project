"""Build/verify the source-only 24-pair audit; no model execution or approvals."""

import argparse
import json
from pathlib import Path

from latent_probes.sampled_source_audit import (
    build_packet,
    check_distribution,
    validate_ledger,
    verify_packet,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("build", "verify", "check-ledger", "check-sdist"))
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--dist-dir", type=Path)
    args = parser.parse_args(argv)
    if args.phase == "check-ledger" and args.ledger is None:
        parser.error("check-ledger requires --ledger")
    if args.phase == "check-sdist" and args.dist_dir is None:
        parser.error("check-sdist requires --dist-dir")
    if args.phase == "build":
        build_packet(args.packet)
        result = verify_packet(args.packet)
    elif args.phase == "check-ledger":
        result = validate_ledger(args.packet, args.ledger)
    elif args.phase == "check-sdist":
        result = check_distribution(args.packet, args.dist_dir)
    else:
        result = verify_packet(args.packet)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
