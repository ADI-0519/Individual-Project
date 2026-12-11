"""Prepare, execute or replay the independent grouped factual EOT adaptation."""

import argparse
import json
from pathlib import Path

from latent_probes.confound_aware_probe_run import MODEL, execute, prepare, replay, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "verify", "execute", "replay"))
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--source-directory")
    parser.add_argument("--resume-unstarted", action="store_true")
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    if args.phase == "prepare":
        if args.source_directory is None:
            parser.error("prepare requires --source-directory")
        result = prepare(args.run, args.source_directory)["budgets"]
    elif args.phase == "verify":
        result = {"status": "verified", "budgets": verify(args.run)[0]["budgets"], "model_calls": 0}
    elif args.phase == "replay":
        result = replay(args.run, refit=args.refit)
    else:
        verify(args.run)
        if (args.run / "manifest.json").exists():
            raise FileExistsError("Already sealed; no model load")
        from latent_probes.backends import HFBackend

        backend = HFBackend(MODEL)
        try:
            result = execute(
                args.run,
                backend,
                resume_unstarted=args.resume_unstarted,
                progress=lambda line: print(line, flush=True),
            )
        finally:
            backend.close()
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
