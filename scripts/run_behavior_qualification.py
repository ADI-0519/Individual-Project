"""Prepare, seal or execute finite exposed-A/B behavioral development."""

import argparse
import json
from pathlib import Path

from latent_probes.behavior_qualification_run import execute, prepare, seal


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("prepare", help="Tokenizer only; no model weights")
    for name in ("bank", "historical-protocol", "frozen-fit", "protocol", "output"):
        prep.add_argument("--" + name, type=Path, required=True)
    prep.add_argument("--model-key", choices=("llama", "qwen"), required=True)
    prep.add_argument("--source", type=Path, action="append", default=[])
    sealing = sub.add_parser("seal", help="Bind both offline prepared model plans")
    sealing.add_argument("--prepared-root", type=Path, required=True)
    sealing.add_argument("--output", type=Path, required=True)
    run = sub.add_parser("execute", help="No retries or resume; one prefill + one generation")
    for name in ("prepared", "seal", "output"):
        run.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode == "prepare":
        result = prepare(
            args.bank,
            args.model_key,
            args.historical_protocol,
            args.frozen_fit,
            args.output,
            protocol_path=args.protocol,
            source_paths=args.source,
        )["preflight"]
    elif args.mode == "seal":
        result = seal(args.prepared_root, args.output)
    else:
        result = execute(args.prepared, args.output, seal_path=args.seal)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
