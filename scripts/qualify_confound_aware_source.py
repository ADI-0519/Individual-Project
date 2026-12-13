"""Development-only qualification of the fixed factual EOT readout."""

import argparse
import json
from pathlib import Path

from latent_probes.confound_aware_source_qualification import (
    MODEL,
    execute,
    prepare,
    replay,
    verify,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "verify", "execute", "replay"))
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--fit-run", required=True, type=Path)
    parser.add_argument("--resume-unstarted", action="store_true")
    parser.add_argument("--native-tokenizer", action="store_true")
    args = parser.parse_args(argv)
    if args.native_tokenizer and args.phase != "replay":
        parser.error("--native-tokenizer applies only to replay")
    if args.phase == "prepare":
        result = prepare(args.run, args.fit_run)["budgets"]
    elif args.phase == "verify":
        result = {
            "status": "verified",
            "budgets": verify(args.run, args.fit_run)["budgets"],
            "model_calls": 0,
        }
    elif args.phase == "replay":
        tokenizer, limit = None, 131072
        if args.native_tokenizer:
            from transformers import AutoConfig, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                MODEL.model_id, revision=MODEL.revision, local_files_only=True
            )
            limit = AutoConfig.from_pretrained(
                MODEL.model_id, revision=MODEL.revision, local_files_only=True
            ).max_position_embeddings
        result = replay(args.run, args.fit_run, tokenizer=tokenizer, context_limit=limit)
    else:
        verify(args.run, args.fit_run)
        if (args.run / "manifest.json").exists():
            raise FileExistsError("Qualification is sealed; no model load")
        from latent_probes.backends import HFBackend

        backend = HFBackend(MODEL)
        try:
            result = execute(
                args.run,
                args.fit_run,
                backend,
                resume_unstarted=args.resume_unstarted,
                progress=lambda line: print(line, flush=True),
            )
        finally:
            backend.close()
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
