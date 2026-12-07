"""Build/replay the paired source bank; never load a model or launch inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from latent_probes.contextual_claims import load_bank, read_document
from latent_probes.contextual_claims_packet import (
    AUTHOR_PATHS,
    PROJECT_ROOT,
    build_packet,
    check_distribution,
    verify_packet,
)
from latent_probes.contextual_claims_review import validate_review


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("build", "verify", "check-review", "preflight-tokenizer", "check-sdist")
    )
    parser.add_argument("--packet", required=True, type=Path)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--tokenizer-snapshot", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    parser.add_argument("--dist-dir", type=Path)
    args = parser.parse_args(argv)
    if args.phase == "check-review" and args.ledger is None:
        parser.error("check-review requires a separate --ledger file")
    if args.phase == "check-sdist":
        if args.dist_dir is None:
            parser.error("check-sdist requires --dist-dir")
        print(json.dumps(check_distribution(args.packet, args.dist_dir), sort_keys=True))
        return 0
    if args.phase == "preflight-tokenizer":
        if args.tokenizer_snapshot is None or args.output is None:
            parser.error("preflight-tokenizer requires --tokenizer-snapshot and --output")
        from latent_probes.contextual_claims_tokenizer import preflight

        result = preflight(
            args.packet,
            args.tokenizer_snapshot,
            args.output,
            max_input_tokens=args.max_input_tokens,
        )
        print(json.dumps(result, sort_keys=True))
        return 0
    if args.phase == "build":
        build_packet(args.packet)
    result = verify_packet(args.packet)
    if args.phase == "check-review":
        bank = load_bank([PROJECT_ROOT / name for name in AUTHOR_PATHS])
        result = validate_review(
            read_document(args.packet / "review_packet.json"), read_document(args.ledger), bank
        )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
