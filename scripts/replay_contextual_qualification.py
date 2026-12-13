"""Collect or model-free replay a sealed contextual qualification run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from latent_probes.contextual_qualification_release import check_distribution, collect, replay


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    collector = phases.add_parser("collect")
    collector.add_argument("--run", type=Path, required=True)
    collector.add_argument("--output", type=Path, required=True)
    replayer = phases.add_parser("replay")
    replayer.add_argument("--bundle", type=Path, required=True)
    replayer.add_argument("--receipt", type=Path)
    archive = phases.add_parser("check-sdist", aliases=["check-distribution"])
    archive.add_argument("--bundle", type=Path, required=True)
    archive.add_argument("--dist-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.phase == "collect":
        result = collect(args.run, args.output)
    elif args.phase == "replay":
        result = replay(args.bundle, receipt=args.receipt)
    else:
        result = check_distribution(args.bundle, args.dist_dir)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
