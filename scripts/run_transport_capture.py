"""Prepare or execute the fixed fresh-context transport capture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from latent_probes.transport_capture import capture, prepare


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("prepare", help="Tokenizer/config only; no model weights")
    prep.add_argument("--bank", type=Path, required=True)
    prep.add_argument("--model", choices=("llama", "qwen"), required=True)
    prep.add_argument("--old-protocol", type=Path, required=True)
    prep.add_argument("--frozen-fit", type=Path, required=True)
    prep.add_argument("--protocol", type=Path, required=True)
    prep.add_argument("--source", type=Path, action="append", default=[])
    prep.add_argument("--output", type=Path, required=True)
    execute = sub.add_parser("capture", help="Requires both-model authorization; no retries")
    execute.add_argument("--prepared", type=Path, required=True)
    execute.add_argument("--output", type=Path, required=True)
    execute.add_argument("--authorization", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode == "prepare":
        result = prepare(
            args.bank,
            args.model,
            args.old_protocol,
            args.frozen_fit,
            args.output,
            protocol_path=args.protocol,
            source_paths=args.source,
        )["preflight"]
    else:
        result = capture(args.prepared, args.output, authorization_path=args.authorization)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
