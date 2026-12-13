"""Prepare, qualify and run the fixed prose-only transport comparator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from latent_probes.transport_prose import (
    execute_fresh,
    prepare_fresh,
    prepare_qualification,
    qualify,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("prepare-qualification", "prepare-fresh"):
        prep = sub.add_parser(mode, help="Tokenizer only; no model weights")
        prep.add_argument("--bank", type=Path, required=True)
        prep.add_argument("--old-model-protocol", type=Path, required=True)
        prep.add_argument("--output", type=Path, required=True)
        prep.add_argument("--protocol", type=Path, required=True)
        prep.add_argument("--source", type=Path, action="append", default=[])
        if mode == "prepare-fresh":
            prep.add_argument("--qualification-result", type=Path, required=True)
    qual = sub.add_parser("qualify", help="Two frozen candidates on old A/B only")
    qual.add_argument("--prepared", type=Path, required=True)
    qual.add_argument("--output", type=Path, required=True)
    execute = sub.add_parser("execute-fresh", help="Requires main-study both-model authorization")
    execute.add_argument("--prepared", type=Path, required=True)
    execute.add_argument("--output", type=Path, required=True)
    execute.add_argument("--authorization", type=Path, required=True)
    execute.add_argument("--latent-prepared", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode == "prepare-qualification":
        result = prepare_qualification(
            args.bank,
            args.old_model_protocol,
            args.output,
            protocol_path=args.protocol,
            source_paths=args.source,
        )["preflight"]
    elif args.mode == "prepare-fresh":
        result = prepare_fresh(
            args.bank,
            args.qualification_result,
            args.old_model_protocol,
            args.output,
            protocol_path=args.protocol,
            source_paths=args.source,
        )["preflight"]
    elif args.mode == "qualify":
        result = qualify(args.prepared, args.output)
    else:
        result = execute_fresh(
            args.prepared,
            args.output,
            authorization_path=args.authorization,
            latent_prepared_dir=args.latent_prepared,
        )
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
