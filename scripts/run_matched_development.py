"""Reuse one frozen model load for the two fixed, development-only assays."""

import argparse
import json
from pathlib import Path

from latent_probes import matched_reporting_behaviour as behaviour
from latent_probes import matched_reporting_run as capture
from latent_probes.sampled_source_audit import verify_packet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("verify", "execute"))
    parser.add_argument("--behaviour", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--resume-unstarted", action="store_true")
    args = parser.parse_args()
    verify_packet(behaviour.PROJECT_ROOT / "docs/review/sampled_source_audit_v1")
    b_plan, c_plan = behaviour.verify(args.behaviour), capture.verify(args.capture)
    if behaviour.MODEL != capture.MODEL or b_plan["bank_sha256"] != c_plan["bank_sha256"]:
        raise ValueError("Development arms disagree on model or source bank")
    if b_plan["prefixes"] != c_plan["prefixes"]:
        raise ValueError("Development arms must use exactly the same 144 prefixes")
    if args.phase == "verify":
        print(
            json.dumps(
                {
                    "status": "verified",
                    "behaviour": b_plan["budgets"],
                    "capture": c_plan["budgets"],
                    "model_calls": 0,
                }
            )
        )
        return
    b_sealed = (args.behaviour / "manifest.json").exists()
    c_sealed = (args.capture / "manifest.json").exists()
    if b_sealed and c_sealed:
        behaviour.replay(args.behaviour)
        capture.replay_run(args.capture)
        print(json.dumps({"status": "both_already_sealed", "model_calls": 0}))
        return
    from latent_probes.backends import HFBackend

    backend = HFBackend(behaviour.MODEL)
    try:
        if not b_sealed:
            behaviour.execute(args.behaviour, backend, resume_unstarted=args.resume_unstarted)
        else:
            behaviour.replay(args.behaviour, tokenizer=backend.tokenizer)
        if not c_sealed:
            capture.execute(args.capture, backend, resume_unstarted=args.resume_unstarted)
        else:
            capture.replay_run(args.capture, tokenizer=backend.tokenizer)
    finally:
        backend.close()
    print(json.dumps({"status": "both_complete", "main_study_authorized": False}))


if __name__ == "__main__":
    main()
