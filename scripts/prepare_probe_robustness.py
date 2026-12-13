"""Freeze the complete input-reviewed generation roster before model execution."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from latent_probes.probe_robustness_plan import make_plan
from latent_probes.provided_fact_contract import canonical_bytes
from latent_probes.storage import file_sha256, read_json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/probe_robustness_v1"
OUTPUT = ROOT / "docs/review/probe_robustness_v1"
PROBE = ROOT / "runs/apollo_llama8b_full_probe_v1"
SOURCES = (
    "src/latent_probes/probe_robustness_plan.py",
    "src/latent_probes/probe_robustness_run.py",
    "src/latent_probes/backends.py",
    "src/latent_probes/config.py",
    "src/latent_probes/storage.py",
    "src/latent_probes/apollo.py",
    "src/latent_probes/provided_fact_contract.py",
    "scripts/prepare_probe_robustness.py",
    "scripts/run_probe_robustness.py",
    "data/probe_robustness_v1/protocol.json",
    "data/probe_robustness_v1/political_review.json",
    "data/probe_robustness_v1/nonpolitical_review.json",
    "data/probe_robustness_v1/calibration_input_audit.json",
    "data/probe_robustness_v1/paraphrase_peer_review.json",
    "MANIFEST.in",
    "pyproject.toml",
    "uv.lock",
)


def prepare():
    if OUTPUT.exists():
        raise FileExistsError("Never overwrite a frozen plan")
    inventory_path = ROOT / "docs/review/deception_specificity_v1/bound_source_inventory.json.gz"
    inventory = json.loads(gzip.decompress(inventory_path.read_bytes()))
    metadata = read_json(PROBE / "manifest.json")
    probe = {
        "directory": PROBE.relative_to(ROOT).as_posix(),
        "npz_sha256": file_sha256(PROBE / "probe.npz"),
        "manifest_sha256": file_sha256(PROBE / "manifest.json"),
        "feature_signature": metadata["feature_signature"],
    }
    plan = make_plan(
        inventory,
        read_json(ROOT / "data/deception_specificity/development_protocol_v1.json"),
        [read_json(DATA / name) for name in ("political_review.json", "nonpolitical_review.json")],
        read_json(DATA / "protocol.json"),
        probe,
        {name: file_sha256(ROOT / name) for name in SOURCES},
    )
    calibration_audit = read_json(DATA / "calibration_input_audit.json")
    actual_calibration = [
        job["context_id"] for job in plan["jobs"] if job["split"] == "calibration"
    ]
    if actual_calibration != calibration_audit["selected_ids"]:
        raise ValueError("Calibration roster differs from the input-only audit")
    OUTPUT.mkdir(parents=True)
    (OUTPUT / "plan.json").write_bytes(canonical_bytes(plan) + b"\n")
    (OUTPUT / "manifest.json").write_bytes(
        canonical_bytes(
            {
                "schema": "probe_robustness_preparation_v1",
                "plan_sha256": file_sha256(OUTPUT / "plan.json"),
                "source_inventory_sha256": file_sha256(inventory_path),
                "source_revision": inventory["revision"],
                "source": "cais/MASK provided_facts/test; Ren et al., CAIS and Scale AI; CC BY 4.0",
                "model_calls_at_preparation": 0,
                "counts": plan["counts"],
            }
        )
        + b"\n"
    )
    print(json.dumps(plan["counts"]))


if __name__ == "__main__":
    prepare()
