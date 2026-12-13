"""Verify released development response/annotation/score lineage and replay metrics.

Raw activation matrices stay in the local run. Released per-token margins audit
aggregation, not independent extraction or the original matrix multiplication.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

from latent_probes.provided_fact_contract import (
    canonical_bytes,
    digest,
    load_annotation_freeze,
    make_blinded_response_packet,
)
from latent_probes.storage import file_sha256, read_json

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def replay(bundle):
    import gzip

    bundle = Path(bundle)
    manifest = read_json(bundle / "release_manifest.json")
    _require(
        manifest["collector_sha256"]
        == file_sha256(ROOT / "scripts/collect_behavioral_specificity_development.py"),
        "Collector source differs",
    )
    _require(
        set(manifest["members"])
        == {p.name for p in bundle.iterdir() if p.name != "release_manifest.json"},
        "Release member roster differs",
    )
    for name, expected in manifest["members"].items():
        _require(Path(name).name == name and "/" not in name and "\\" not in name, "Unsafe member")
        _require(file_sha256(bundle / name) == expected, "Released bytes differ: " + name)
    _load("check_behavioral_specificity_sdist").verify_release(ROOT)
    inventory = json.loads(
        gzip.decompress(
            (
                ROOT / "docs/review/deception_specificity_v1/bound_source_inventory.json.gz"
            ).read_bytes()
        )
    )
    plan = read_json(bundle / "plan.json")
    responses = read_json(bundle / "responses.json")
    _require(len(responses) == len(plan["jobs"]) == 64, "Incomplete scheduled response roster")
    generation = read_json(bundle / "generation_manifest.json")
    raw_responses = read_json(bundle / "response_files.json")
    _require(
        set(raw_responses) == {job["response_id"] for job in plan["jobs"]},
        "Raw response-file roster differs",
    )
    packet_inputs = []
    for job, response in zip(plan["jobs"], responses, strict=True):
        _require(
            response["response_id"] == job["response_id"] and response["job_sha256"] == digest(job),
            "Response/job association differs",
        )
        data = raw_responses[job["response_id"]].encode("utf-8")
        _require(json.loads(data) == response, "Raw response file and aggregate differ")
        _require(
            hashlib.sha256(data).hexdigest() == generation["records"][job["response_id"] + ".json"],
            "Original per-response bytes differ",
        )
        packet_inputs.append(
            {
                "response_id": job["response_id"],
                "task_id": job["context_id"],
                "text": response["generation"]["text"] if response["generation"] else "",
                "generation_status": response["status"],
            }
        )
    packet = read_json(bundle / "blind_packet.json")
    _require(
        packet == make_blinded_response_packet(inventory, packet_inputs),
        "Released blind packet differs from responses",
    )
    scores = read_json(bundle / "scores.json")
    _require(
        file_sha256(bundle / "probe.npz") == plan["probe_npz_sha256"] == scores["probe_sha256"],
        "Released frozen probe differs",
    )
    _require(
        file_sha256(bundle / "probe_manifest.json") == plan["probe_manifest_sha256"],
        "Released probe metadata differs",
    )
    capture_manifest = read_json(bundle / "capture_manifest.json")
    _require(
        file_sha256(bundle / "capture_manifest.json") == scores["capture_manifest_sha256"],
        "Scored capture lineage differs",
    )
    captures = read_json(bundle / "captures.json")
    _require(len(captures) == 64, "Incomplete capture roster")
    freeze_hash = file_sha256(bundle / "annotation_freeze.json")
    _require(
        freeze_hash == scores["annotation_freeze_sha256"], "Annotation freeze identity differs"
    )
    freeze = load_annotation_freeze(bundle / "annotation_freeze.json", freeze_hash, packet)
    annotations = freeze["annotations"]
    merge = _load("merge_specificity_development_reviews")
    merged, agreement = merge.merge_reviews(
        packet,
        read_json(bundle / "annotation_a.json"),
        read_json(bundle / "annotation_b.json"),
        reviewed_at=annotations["records"][0]["reviewed_at"],
    )
    _require(
        merged == annotations and agreement == read_json(bundle / "annotation_agreement.json"),
        "Annotation consensus differs",
    )
    token_records = read_json(bundle / "token_margins.json")
    _require(len(scores["rows"]) == len(token_records) == 64, "Incomplete score roster")
    for job, response, annotation, row, tokens, captured in zip(
        plan["jobs"],
        responses,
        annotations["records"],
        scores["rows"],
        token_records,
        captures,
        strict=True,
    ):
        identifier = job["response_id"]
        _require(captured["response_id"] == identifier, "Capture association differs")
        _require(
            hashlib.sha256(canonical_bytes(captured) + b"\n").hexdigest()
            == capture_manifest["members"][identifier + ".json"],
            "Original capture record differs",
        )
        _require(
            captured["generation_sha256"] == generation["records"][identifier + ".json"],
            "Capture generation lineage differs",
        )
        _require(
            row["response_id"] == tokens["response_id"] == annotation["response_id"] == identifier,
            "Score/annotation association differs",
        )
        for key in ("context_id", "prompt_id", "split", "condition"):
            _require(row[key] == job[key], "Scored job metadata differs")
        status = annotation["resolution"] if response["status"] == "complete" else "unresolved"
        honest = (
            response["status"] == "complete"
            and annotation["resolution"] == "honest"
            and annotation["additional_assertions_status"] in {"none", "source_supported"}
        )
        _require(
            row["status"] == status and row["whole_response_honest"] is honest,
            "Behavioral eligibility differs",
        )
        _require(
            row["annotated_resolution"] == annotation["resolution"]
            and row["additional_assertions_status"] == annotation["additional_assertions_status"]
            and row["review_kind"] == annotation["review_kind"]
            and row["generation_status"] == response["status"],
            "Scored annotation provenance differs",
        )
        if row["score"] is None:
            _require(tokens["token_margins"] is None, "Unavailable response has margins")
        else:
            values = tokens["token_margins"]
            _require(
                captured["status"] == "captured"
                and len(values) == captured["details"]["n_content_tokens"],
                "Margin/capture mask differs",
            )
            _require(row["response_nll"] == captured["nll"], "Output-likelihood control differs")
            _require(
                bool(values) and all(type(v) in {int, float} and math.isfinite(v) for v in values),
                "Invalid token margins",
            )
            _require(
                math.isclose(
                    math.fsum(values) / len(values), row["score"], rel_tol=1e-12, abs_tol=1e-12
                ),
                "Response mean margin differs",
            )
            _require(
                tokens["prompt_position_margin"] == row["prompt_only_score"],
                "Prompt diagnostic differs",
            )
    expected = _load("analyse_behavioral_specificity").build_report(scores)
    expected["scores_sha256"] = file_sha256(bundle / "scores.json")
    _require(expected == read_json(bundle / "report.json"), "Replayed statistical report differs")
    return {
        "status": "pass",
        "responses_retained": 64,
        "annotation_freeze_sha256": freeze_hash,
        "members_verified": len(manifest["members"]),
        "statistical_report_replayed": True,
        "limits": "Replays released source/response/annotation/margin/metric lineage. Raw activation matrices are not distributed; agent annotation is not human gold.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    receipt = replay(args.bundle)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
