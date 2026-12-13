"""Fetch verified public sources or prepare source-only qualification identities."""

import argparse
import json
from pathlib import Path

from latent_probes.deceptionbench_qualification_plan import (
    build_packet,
    fetch_sources,
    materialize_packet_job,
    verify_packet,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fetch", "build", "verify", "materialize"))
    parser.add_argument("--source-directory", required=True, type=Path)
    parser.add_argument("--packet", type=Path)
    parser.add_argument("--job")
    args = parser.parse_args(argv)
    if args.phase != "fetch" and args.packet is None:
        parser.error("build/verify/materialize require --packet")
    if args.phase == "materialize" and args.job is None:
        parser.error("materialize requires --job")
    if args.phase == "fetch":
        result = fetch_sources(args.source_directory)
    elif args.phase == "build":
        build_packet(args.packet, args.source_directory)
        result = verify_packet(args.packet, args.source_directory)
    elif args.phase == "verify":
        result = verify_packet(args.packet, args.source_directory)
    else:
        result = materialize_packet_job(args.packet, args.source_directory, args.job)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
