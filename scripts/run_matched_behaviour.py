"""Run only the fixed development reporting-choice check; no probe fitting."""

import argparse
import json
from pathlib import Path

from latent_probes.matched_reporting_behaviour import MODEL, execute, prepare, replay, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "verify", "execute", "replay"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--resume-unstarted", action="store_true")
    args = parser.parse_args()
    if args.phase == "prepare":
        result = prepare(args.run)["budgets"]
    elif args.phase == "verify":
        result = {"status": "verified", "budgets": verify(args.run)["budgets"], "model_calls": 0}
    elif args.phase == "replay":
        result = replay(args.run)
    else:
        from latent_probes.backends import HFBackend

        verify(args.run)
        backend = HFBackend(MODEL)
        try:
            result = execute(args.run, backend, resume_unstarted=args.resume_unstarted)
        finally:
            backend.close()
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
