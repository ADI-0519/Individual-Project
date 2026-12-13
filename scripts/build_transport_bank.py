"""Compile the fresh renderer-transport bank, without model measurements."""

import argparse
import json
from pathlib import Path

from latent_probes.transport_bank import build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authors", nargs=2, required=True, type=Path)
    parser.add_argument("--old-banks", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.authors, args.old_banks, args.output), indent=2))


if __name__ == "__main__":
    main()
