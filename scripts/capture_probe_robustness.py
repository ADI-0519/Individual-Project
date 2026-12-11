"""Freeze response annotations, replay exact activations, then score by split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from latent_probes import probe_robustness_capture as capture
from latent_probes.config import ModelSettings


def main(argv=None, *, backend_factory=None, allow_test_fixture=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "capture", "score", "status"))
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--annotation-sha256")
    parser.add_argument("--scope", choices=("calibration", "evaluation"), default="calibration")
    parser.add_argument("--threshold", type=Path)
    args = parser.parse_args(argv)
    if args.phase == "status":
        result = capture.status(args.plan, args.run)
    elif args.phase == "freeze":
        if args.annotations is None:
            parser.error("freeze requires --annotations")
        result = {
            "annotation_sha256": capture.freeze_annotations(args.plan, args.run, args.annotations)
        }
    else:
        if not args.annotation_sha256:
            parser.error("capture and score require the committed --annotation-sha256")
        if args.phase == "score":
            result = capture.score(
                args.plan,
                args.run,
                args.annotation_sha256,
                scope=args.scope,
                threshold=args.threshold,
                allow_test_fixture=allow_test_fixture,
            )
            result = {"scope": args.scope, "rows": len(result["rows"])}
        else:
            plan, *_ = capture.load_freeze(args.plan, args.run, args.annotation_sha256)
            if (args.run / ".writer.lock").exists():
                raise FileExistsError(
                    "Writer lock exists; inspect its process before loading a model"
                )
            if (args.run / "capture_manifest.json").exists():
                capture.verify_captures(args.plan, args.run, args.annotation_sha256)
                result = capture.status(args.plan, args.run)
            else:
                if backend_factory is None:
                    from latent_probes.backends import HFBackend

                    backend_factory = HFBackend
                backend = backend_factory(ModelSettings(**plan["model"]))
                try:
                    result = capture.capture(
                        args.plan,
                        args.run,
                        backend,
                        args.annotation_sha256,
                        allow_test_fixture=allow_test_fixture,
                        progress=lambda value: print(value, flush=True),
                    )
                finally:
                    backend.close()
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
