"""Read the frozen matched archive across Python runtimes without rewriting it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from latent_probes.archived_matched_replay import replay_archive
from latent_probes.provided_fact_contract import canonical_bytes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("Choose a fresh replay receipt; do not overwrite evidence")
    result = replay_archive(args.run)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        stream.write(canonical_bytes(result) + b"\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "mode": result["mode"],
                "differing_float_leaves": len(result["differing_float_leaves"]),
                "model_calls": 0,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
