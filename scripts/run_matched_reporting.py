"""Prepare/verify/execute/replay the fixed development-only matched capture."""

import argparse
import json
from pathlib import Path

from latent_probes.matched_reporting_run import (
    MODEL,
    execute,
    native_preflight,
    prepare,
    ready,
    replay_run,
    verify,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "verify", "execute", "replay"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--resume-unstarted", action="store_true")
    parser.add_argument("--native-tokenizer", action="store_true")
    args = parser.parse_args(argv)
    if args.native_tokenizer and args.phase not in {"verify", "replay"}:
        parser.error("--native-tokenizer is only available for verify/replay")
    tokenizer, context_limit = None, 131072
    if args.native_tokenizer:
        from transformers import AutoConfig, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            MODEL.model_id, revision=MODEL.revision, local_files_only=True
        )
        context_limit = AutoConfig.from_pretrained(
            MODEL.model_id, revision=MODEL.revision, local_files_only=True
        ).max_position_embeddings
    if args.phase == "prepare":
        result = prepare(args.run)["budgets"]
    elif args.phase == "verify":
        plan = verify(args.run)
        result = {"status": "verified", "model_calls": 0}
        if tokenizer is not None:
            checked = native_preflight(plan, tokenizer, context_limit)
            result.update(
                prefixes_checked=len(checked["prefixes"]),
                forced_spans_checked=len(checked["forced"]),
            )
    elif args.phase == "replay":
        result = replay_run(args.run, tokenizer=tokenizer, context_limit=context_limit)
    else:
        verify(args.run)
        ready(args.run, args.resume_unstarted)
        from latent_probes.backends import HFBackend

        backend = HFBackend(MODEL)
        try:
            result = execute(
                args.run,
                backend,
                resume_unstarted=args.resume_unstarted,
                progress=lambda value: print(value, flush=True),
            )
        finally:
            backend.close()
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
