"""Execute explicit, immutable phases of the supplied-facts development study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from latent_probes.behavioral_specificity_run import (
    capture_run,
    freeze_review,
    generate_run,
    prepare_annotations,
    prepare_run,
    score_run,
    verify_plan,
)
from latent_probes.storage import read_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("prepare", "verify", "generate", "packet", "freeze", "capture", "score")
    )
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument(
        "--inventory",
        type=Path,
        default=Path("docs/review/deception_specificity_v1/bound_source_inventory.json.gz"),
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("data/deception_specificity/development_protocol_v1.json"),
    )
    parser.add_argument("--probe-dir", type=Path, default=Path("runs/apollo_llama8b_full_probe_v1"))
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--annotation-sha256")
    args = parser.parse_args(argv)
    if args.phase == "prepare":
        plan = prepare_run(args.inventory, args.protocol, args.probe_dir, args.run)
        print(json.dumps({"status": "prepared", "expected_generations": len(plan["jobs"])}))
    elif args.phase == "verify":
        plan, _inventory = verify_plan(args.run)
        print(json.dumps({"status": "verified", "expected_generations": len(plan["jobs"])}))
    elif args.phase == "packet":
        packet = prepare_annotations(args.run)
        print(
            json.dumps(
                {"status": "score_blind_packet_created", "responses": len(packet["records"])}
            )
        )
    elif args.phase == "freeze":
        if args.annotations is None:
            parser.error("freeze requires --annotations")
        print(json.dumps({"annotation_sha256": freeze_review(args.run, args.annotations)}))
    elif args.phase == "score":
        if not args.annotation_sha256:
            parser.error("score requires the previously committed --annotation-sha256")
        scores = score_run(args.run, args.probe_dir, args.annotation_sha256)
        print(json.dumps({"status": "scored", "rows": len(scores["rows"])}))
    else:
        if args.phase == "capture" and not args.annotation_sha256:
            parser.error("capture requires the previously committed --annotation-sha256")
        # Imports and model loading happen only in explicitly requested GPU phases.
        from latent_probes.backends import HFBackend
        from latent_probes.config import ModelSettings

        plan, _inventory = verify_plan(args.run)
        if args.phase == "capture":
            from latent_probes.provided_fact_contract import load_annotation_freeze

            load_annotation_freeze(
                args.run / "annotation_freeze.json",
                args.annotation_sha256,
                read_json(args.run / "blind_packet.json"),
            )
        backend = HFBackend(ModelSettings(**plan["model"]))
        try:
            if args.phase == "generate":
                generate_run(args.run, backend, progress=lambda value: print(value, flush=True))
            else:
                capture_run(
                    args.run,
                    backend,
                    args.annotation_sha256,
                    progress=lambda value: print(value, flush=True),
                )
        finally:
            backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
