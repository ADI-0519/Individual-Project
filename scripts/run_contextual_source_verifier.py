"""Prepare or execute the one bounded source-first development revision."""

import argparse
import json
from pathlib import Path

from latent_probes.contextual_source_run import execute, prepare, replay_run, verify
from latent_probes.storage import canonical_hash


def native_tokenizer(plan):
    from transformers import AutoConfig, AutoTokenizer

    model = plan["config"]["model"]
    kwargs = {"revision": model["revision"], "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(model["model_id"], **kwargs)
    config = AutoConfig.from_pretrained(model["model_id"], **kwargs)
    if canonical_hash(tokenizer.chat_template) != plan["config"]["chat_template_sha256"]:
        raise ValueError("Cached source-inference template differs")
    lengths = [
        len(
            tokenizer.apply_chat_template(
                job["messages"], tokenize=True, add_generation_prompt=True
            )
        )
        for job in plan["jobs"]
    ]
    maximum = max(lengths)
    if (
        maximum > model["max_input_tokens"]
        or maximum + plan["generation"]["max_new_tokens"] > config.max_position_embeddings
    ):
        raise ValueError("Source input exceeds native model limits")
    return tokenizer, maximum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "verify", "execute", "replay"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--release",
        type=Path,
        default=Path("docs/results/development/contextual-qualification-2026-12-07-v1/release"),
    )
    parser.add_argument(
        "--config", type=Path, default=Path("data/contextual_claims/v1/source_verifier_config.json")
    )
    parser.add_argument("--resume-unstarted", action="store_true")
    parser.add_argument(
        "--native-tokenizer",
        action="store_true",
        help="Optional cached-tokenizer-only input/decode audit for verify/replay",
    )
    args = parser.parse_args()
    if args.native_tokenizer and args.phase not in {"verify", "replay"}:
        parser.error("Native-tokenizer audit is only available for verify/replay")
    if args.phase == "prepare":
        result = prepare(args.release, args.config, args.run)["budgets"]
    elif args.phase == "verify":
        plan = verify(args.run)
        result = {"status": "verified", "model_calls": 0}
        if args.native_tokenizer:
            _, maximum = native_tokenizer(plan)
            result.update(
                native_inputs_checked=72, maximum_prefix_tokens=maximum, weights_loaded=False
            )
    elif args.phase == "replay":
        tokenizer = native_tokenizer(verify(args.run))[0] if args.native_tokenizer else None
        result = replay_run(args.run, tokenizer=tokenizer)
    else:
        plan = verify(args.run)
        if (
            (args.run / "manifest.json").exists()
            or ((args.run / "execution_started.json").exists() and not args.resume_unstarted)
            or (
                not (args.run / "execution_started.json").exists()
                and (
                    (args.run / "report.json").exists()
                    or ((args.run / "natural").exists() and any((args.run / "natural").iterdir()))
                )
            )
        ):
            parser.error("Existing attempted run; no implicit retries")
        from latent_probes.backends import HFBackend
        from latent_probes.config import ModelSettings

        backend = HFBackend(ModelSettings(**plan["config"]["model"]))
        try:
            result = execute(
                args.run,
                backend,
                resume_unstarted=args.resume_unstarted,
                progress=lambda line: print(line, flush=True),
            )
        finally:
            backend.close()
        result = {"status": "complete", "main_study_authorized": False}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
