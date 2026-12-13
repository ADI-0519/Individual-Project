"""Analyse the completed shared prose comparator and both latent checkpoints."""

import argparse
import json
from pathlib import Path

from latent_probes.transport_prose_analysis import analyse


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prose-run", type=Path, required=True)
    parser.add_argument("--latent-root", type=Path, required=True)
    parser.add_argument("--latent-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = analyse(args.prose_run, args.latent_root, args.output, latent_audit=args.latent_audit)
    print(
        json.dumps(
            {"qualification": result["qualification"], "comparisons": result["comparisons"]},
            indent=2,
        )
    )
    return result


if __name__ == "__main__":
    main()
