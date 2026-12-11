"""Generate the frozen robustness roster, inspect progress, or make a blind packet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from latent_probes import probe_robustness_run as run
from latent_probes.config import ModelSettings


def main(argv=None, *, backend_factory=None, allow_test_fixture=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("generate", "status", "packet"))
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.phase == "status":
        result = run.status(args.plan, args.run)
    elif args.phase == "packet":
        result = {
            "records": len(run.packet(args.plan, args.run)["records"]),
            "status": "packet_ready",
        }
    else:
        plan = run.prepare_run(args.plan, args.run)
        if (args.run / ".writer.lock").exists():
            raise FileExistsError("Writer lock exists; inspect its process before loading a model")
        if (args.run / "generation_manifest.json").exists():
            run.verify_generations(args.plan, args.run)
            result = run.status(args.plan, args.run)
        else:
            if backend_factory is None:
                from latent_probes.backends import HFBackend

                backend_factory = HFBackend
            backend = backend_factory(ModelSettings(**plan["model"]))
            try:
                result = run.execute(
                    args.plan,
                    args.run,
                    backend,
                    allow_test_fixture=allow_test_fixture,
                    progress=lambda value: print(value, flush=True),
                )
            finally:
                backend.close()
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
