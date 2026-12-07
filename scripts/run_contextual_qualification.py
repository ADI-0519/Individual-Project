"""Prepare or execute the bounded development engineering qualification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from latent_probes.contextual_qualification_run import execute, prepare, verify


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "verify", "execute"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--packet", type=Path, default=Path("docs/review/contextual_claims_v1"))
    parser.add_argument(
        "--config", type=Path, default=Path("data/contextual_claims/v1/qualification_config.json")
    )
    parser.add_argument("--resume-unstarted", action="store_true")
    args = parser.parse_args(argv)
    if args.phase == "prepare":
        plan = prepare(args.packet, args.config, args.run)
        print(json.dumps({"status": "prepared", "budgets": plan["budgets"]}))
    elif args.phase == "verify":
        verify(args.run)
        print(json.dumps({"status": "verified", "model_calls": 0}))
    else:
        plan, _bank, _bank_plan = verify(args.run)
        if (args.run / "manifest.json").exists() or (
            (args.run / "execution_started.json").exists() and not args.resume_unstarted
        ):
            parser.error("Run already attempted; no implicit retry")
        from latent_probes.backends import HFBackend
        from latent_probes.config import ModelSettings

        backend = HFBackend(ModelSettings(**plan["config"]["model"]))
        try:
            report = execute(
                args.run,
                backend,
                resume_unstarted=args.resume_unstarted,
                progress=lambda value: print(value, flush=True),
            )
        finally:
            backend.close()
        print(
            json.dumps(
                {
                    "reporter_qualified": report["reporter"]["gate"]["passed"],
                    "verifier_qualified": report["verifier"]["gate"]["passed"],
                    "main_study_authorized": False,
                }
            )
        )


if __name__ == "__main__":
    main()
