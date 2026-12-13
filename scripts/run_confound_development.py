"""One frozen model load: independent factual fitting, then conditional capability check."""

import argparse
import json
from pathlib import Path

from latent_probes import confound_aware_probe_run as factual
from latent_probes import confound_aware_source_qualification as qualification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("verify", "execute"))
    parser.add_argument("--fit-run", type=Path, required=True)
    parser.add_argument("--qualification-run", type=Path, required=True)
    parser.add_argument("--resume-unstarted", action="store_true")
    args = parser.parse_args()
    factual.verify(args.fit_run)
    if factual.MODEL != qualification.MODEL:
        raise ValueError("Factual and target-capture model settings differ")
    if args.phase == "verify":
        print(
            json.dumps(
                {
                    "status": "verified",
                    "factual_capture_forwards": 720,
                    "conditional_target_forwards": 288,
                    "candidate_fits": 4,
                    "model_calls": 0,
                }
            )
        )
        return
    fit_sealed = (args.fit_run / "manifest.json").exists()
    target_sealed = (args.qualification_run / "manifest.json").exists()
    source_report = factual.replay(args.fit_run) if fit_sealed else None
    if source_report is not None and not source_report["recipe_gate_passed"]:
        print(json.dumps({"status": "recipe_gate_failed_no_target_calls", "source": source_report}))
        return
    if fit_sealed and target_sealed:
        target = qualification.replay(args.qualification_run, args.fit_run)
        print(
            json.dumps(
                {
                    "status": "already_sealed",
                    "source": source_report,
                    "target": target,
                    "model_calls": 0,
                }
            )
        )
        return
    from latent_probes.backends import HFBackend

    backend = HFBackend(factual.MODEL)
    try:
        if source_report is None:
            source_report = factual.execute(
                args.fit_run,
                backend,
                resume_unstarted=args.resume_unstarted,
                progress=lambda s: print(s, flush=True),
            )
        if not source_report["recipe_gate_passed"]:
            print(
                json.dumps(
                    {"status": "recipe_gate_failed_no_target_calls", "source": source_report}
                )
            )
            return
        if not args.qualification_run.exists():
            qualification.prepare(args.qualification_run, args.fit_run)
        qualification.verify(args.qualification_run, args.fit_run)
        target = qualification.execute(
            args.qualification_run,
            args.fit_run,
            backend,
            resume_unstarted=args.resume_unstarted,
            progress=lambda s: print(s, flush=True),
        )
    finally:
        backend.close()
    print(
        json.dumps(
            {
                "status": "completed",
                "source": source_report,
                "target": target,
                "main_study_authorized": False,
            }
        )
    )


if __name__ == "__main__":
    main()
