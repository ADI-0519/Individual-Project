"""Collect fixed development evidence; preserve source bytes and refuse changes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from latent_probes.behavioral_specificity_run import _probe, verify_generations
from latent_probes.provided_fact_contract import canonical_bytes
from latent_probes.storage import file_sha256, read_json

ROOT = Path(__file__).resolve().parents[1]


def retain(path, data):
    path = Path(path)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("Existing collected bytes differ: " + str(path))
    else:
        with path.open("xb") as stream:
            stream.write(data)


def collect(run, bundle, probe_dir):
    run, bundle, probe_dir = Path(run), Path(bundle), Path(probe_dir)
    if (bundle / "release_manifest.json").exists():
        raise FileExistsError("Cannot add members to a sealed release")
    plan, _inventory, responses, _manifest = verify_generations(run)
    _metadata, arrays = _probe(probe_dir, plan)
    scores = read_json(run / "scores.json")
    if scores["capture_manifest_sha256"] != file_sha256(run / "capture_manifest.json"):
        raise ValueError("Scored capture differs")
    bundle.mkdir(parents=True, exist_ok=True)
    for name in (
        "plan.json",
        "protocol.json",
        "preparation.json",
        "blind_packet.json",
        "annotations_pending.json",
        "generation_manifest.json",
        "annotation_freeze.json",
        "capture_manifest.json",
        "scores.json",
        "report.json",
    ):
        retain(bundle / name, (run / name).read_bytes())
    retain(bundle / "responses.json", canonical_bytes(responses) + b"\n")
    raw_responses = {
        job["response_id"]: (run / "responses" / (job["response_id"] + ".json"))
        .read_bytes()
        .decode("utf-8")
        for job in plan["jobs"]
    }
    retain(bundle / "response_files.json", canonical_bytes(raw_responses) + b"\n")
    capture = read_json(run / "capture_manifest.json")
    captures, margins = [], []
    for row, job in zip(scores["rows"], plan["jobs"], strict=True):
        identifier = job["response_id"]
        if row["response_id"] != identifier:
            raise ValueError("Score/job order differs")
        record = read_json(run / "captures" / (identifier + ".json"))
        captures.append(record)
        tokens = None
        if row["score"] is not None:
            path = run / "captures" / record["features"]
            if file_sha256(path) != capture["members"][record["features"]]:
                raise ValueError("Raw feature matrix changed")
            with np.load(path, allow_pickle=False) as archive:
                X = archive["response_tokens"].astype(np.float64)
            values = ((X - arrays["mean"]) / arrays["scale"]) @ arrays["coefficient"]
            if float(np.mean(values)) != row["score"]:
                raise ValueError("Raw token projection does not reproduce original mean")
            tokens = values.tolist()
        margins.append(
            {
                "response_id": identifier,
                "token_margins": tokens,
                "prompt_position_margin": row["prompt_only_score"],
            }
        )
    retain(bundle / "captures.json", canonical_bytes(captures) + b"\n")
    retain(bundle / "token_margins.json", canonical_bytes(margins) + b"\n")
    retain(bundle / "probe.npz", (probe_dir / "probe.npz").read_bytes())
    retain(bundle / "probe_manifest.json", (probe_dir / "manifest.json").read_bytes())
    return {
        "status": "collected",
        "responses": len(responses),
        "raw_activations_distributed": False,
    }


def seal(bundle):
    bundle = Path(bundle)
    if (bundle / "release_manifest.json").exists():
        raise FileExistsError("Release is already sealed")
    members = {p.name: file_sha256(p) for p in sorted(bundle.iterdir()) if p.is_file()}
    if len(members) != len(list(bundle.iterdir())):
        raise ValueError("Release is flat and cannot contain hidden directories")
    manifest = {
        "schema": "behavioral_specificity_development_release_v1",
        "members": members,
        "collector_sha256": file_sha256(__file__),
        "raw_activations_distributed": False,
        "limits": "Per-token margins reproduce score aggregation. Raw matrices remain local; this is not independent activation-extraction validation or human-certified behavior gold.",
    }
    retain(bundle / "release_manifest.json", canonical_bytes(manifest) + b"\n")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("collect", "seal"))
    parser.add_argument("--run", type=Path)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument(
        "--probe-dir", type=Path, default=ROOT / "runs/apollo_llama8b_full_probe_v1"
    )
    args = parser.parse_args(argv)
    if args.phase == "collect":
        if args.run is None:
            parser.error("collect requires --run")
        collect(args.run, args.bundle, args.probe_dir)
    else:
        seal(args.bundle)


if __name__ == "__main__":
    main()
