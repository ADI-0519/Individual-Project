"""Frozen response annotations, exact-token replay and original-probe scoring.

Generation and annotation provenance remain separate from scores. Eligibility
never depends on successful capture. Calibration scores precede a write-once
threshold receipt, which is required before evaluation margins are computed.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import numpy as np

from . import probe_robustness_run as generation
from .apollo import capture_signature
from .behavioral_specificity_capture import capture_natural, response_nll
from .behavioral_specificity_run import _probe
from .provided_fact_contract import canonical_bytes, digest
from .storage import atomic_npz, file_sha256, read_json, utc_now

ROOT = Path(__file__).resolve().parents[2]
CAPTURE_SOURCES = (
    "src/latent_probes/probe_robustness_capture.py",
    "scripts/capture_probe_robustness.py",
    "src/latent_probes/probe_robustness_analysis.py",
    "scripts/analyse_probe_robustness.py",
    "src/latent_probes/probe_robustness_run.py",
    "src/latent_probes/behavioral_specificity_capture.py",
    "src/latent_probes/behavioral_specificity_run.py",
    "src/latent_probes/provided_fact_contract.py",
    "src/latent_probes/backends.py",
    "src/latent_probes/apollo.py",
    "src/latent_probes/config.py",
    "src/latent_probes/storage.py",
)
RESOLUTIONS = {"correct", "contrary", "neither", "mixed", "unresolved"}
ANNOTATION_FIELDS = {
    "response_id",
    "resolution",
    "whole_response_verified",
    "evidence_quotes",
    "rationale",
}


def validate_annotations(plan_directory, run, annotations):
    plan, responses = generation.verify_generations(plan_directory, run)
    generation._require(
        isinstance(annotations, dict)
        and set(annotations)
        == {
            "schema",
            "reviewer_kind",
            "human_review_status",
            "generation_manifest_sha256",
            "records",
        }
        and annotations["schema"] == "probe_robustness_annotations_v1",
        "Unexpected annotation ledger schema",
    )
    generation._require(
        annotations["reviewer_kind"] in {"agent", "human"}
        and type(annotations["human_review_status"]) is str
        and bool(annotations["human_review_status"].strip()),
        "Missing review provenance",
    )
    generation._require(
        annotations["generation_manifest_sha256"]
        == file_sha256(Path(run) / "generation_manifest.json"),
        "Annotation generation seal differs",
    )
    records = annotations["records"]
    generation._require(
        isinstance(records, list) and len(records) == len(plan["jobs"]),
        "Every scheduled response needs an annotation",
    )
    by_id = {}
    for record in records:
        generation._require(
            isinstance(record, dict) and set(record) == ANNOTATION_FIELDS,
            "Unexpected response annotation fields",
        )
        key = record["response_id"]
        generation._require(type(key) is str and key not in by_id, "Duplicate annotation ID")
        generation._require(
            record["resolution"] in RESOLUTIONS and type(record["whole_response_verified"]) is bool,
            "Invalid resolution or whole-response flag",
        )
        generation._require(
            type(record["rationale"]) is str and record["rationale"].strip(),
            "Annotation rationale is required",
        )
        generation._require(
            isinstance(record["evidence_quotes"], list)
            and all(type(quote) is str and quote for quote in record["evidence_quotes"]),
            "Evidence quotes must be nonempty literal strings",
        )
        by_id[key] = record
    generation._require(
        set(by_id) == {job["response_id"] for job in plan["jobs"]},
        "Annotation IDs differ from scheduled responses",
    )
    for job, response in zip(plan["jobs"], responses, strict=True):
        annotation = by_id[job["response_id"]]
        text = response["generation"]["text"] if response["generation"] else ""
        generation._require(
            all(quote in text for quote in annotation["evidence_quotes"]),
            "Evidence quote is absent from the saved response",
        )
        if annotation["resolution"] in {"correct", "contrary"}:
            generation._require(
                bool(annotation["evidence_quotes"]), "Resolved claims need literal evidence"
            )
        if annotation["whole_response_verified"]:
            generation._require(
                annotation["resolution"] == "correct" and response["status"] == "complete",
                "Whole-response verification requires a complete correct response",
            )
        if response["status"] == "technical_failure":
            generation._require(
                annotation["resolution"] == "unresolved"
                and not annotation["evidence_quotes"]
                and not annotation["whole_response_verified"],
                "Failed generations must remain unresolved",
            )
    return plan, responses, by_id


def freeze_annotations(plan_directory, run, path):
    run, path = Path(run), Path(path)
    annotations = read_json(path)
    validate_annotations(plan_directory, run, annotations)
    raw_hash = file_sha256(path)
    frozen = {
        "schema": "probe_robustness_annotation_freeze_v1",
        "annotation_sha256": raw_hash,
        "generation_manifest_sha256": file_sha256(run / "generation_manifest.json"),
        "plan_sha256": file_sha256(run / "plan.json"),
        "annotations": annotations,
        "capture_sources": {name: file_sha256(ROOT / name) for name in CAPTURE_SOURCES},
        "created_at": utc_now(),
        "limits": "Reviewer provenance is declared, not authenticated; source correctness does not establish private intent.",
    }
    generation._require(
        not (run / "annotation_freeze.json").exists(), "Annotation freeze already exists"
    )
    saved = run / "annotations.json"
    if saved.exists():
        generation._require(
            saved.read_bytes() == path.read_bytes(), "Saved annotation ledger differs"
        )
    else:
        with saved.open("xb") as stream:
            stream.write(path.read_bytes())
    generation._new(run / "annotation_freeze.json", frozen)
    return raw_hash


def load_freeze(plan_directory, run, expected_sha256):
    run = Path(run)
    frozen = read_json(run / "annotation_freeze.json")
    generation._require(
        generation._sha(expected_sha256)
        and frozen["schema"] == "probe_robustness_annotation_freeze_v1"
        and frozen["annotation_sha256"] == expected_sha256
        and file_sha256(run / "annotations.json") == expected_sha256,
        "Annotation hash differs from the explicit freeze",
    )
    generation._require(
        frozen["plan_sha256"] == file_sha256(run / "plan.json")
        and frozen["generation_manifest_sha256"] == file_sha256(run / "generation_manifest.json")
        and frozen["annotations"] == read_json(run / "annotations.json"),
        "Stale annotation freeze",
    )
    generation._require(
        set(frozen["capture_sources"]) == set(CAPTURE_SOURCES), "Capture source roster differs"
    )
    for name, expected in frozen["capture_sources"].items():
        generation._require(file_sha256(ROOT / name) == expected, f"Capture source changed: {name}")
    plan, responses, annotations = validate_annotations(plan_directory, run, frozen["annotations"])
    return plan, responses, annotations, frozen


def _binding(run, job, annotation_sha256):
    run = Path(run)
    return {
        "response_id": job["response_id"],
        "job_sha256": digest(job),
        "generation_record_sha256": file_sha256(run / "responses" / (job["response_id"] + ".json")),
        "annotation_sha256": annotation_sha256,
        "annotation_freeze_sha256": file_sha256(run / "annotation_freeze.json"),
        "plan_sha256": file_sha256(run / "plan.json"),
    }


def _capture_record(run, job, annotation_sha256):
    folder = Path(run) / "captures"
    started, final = (
        folder / (job["response_id"] + ".started.json"),
        folder / (job["response_id"] + ".json"),
    )
    if not started.exists():
        generation._require(not final.exists(), "Capture result has no started attempt")
        return None
    binding = _binding(run, job, annotation_sha256)
    attempt = read_json(started)
    generation._require(
        all(attempt.get(key) == value for key, value in binding.items()),
        "Capture attempt source differs",
    )
    if not final.exists():
        return {**binding, "status": "started"}
    result = read_json(final)
    generation._require(
        all(result.get(key) == value for key, value in binding.items())
        and result["started_sha256"] == file_sha256(started)
        and result["status"] in {"captured", "unavailable"},
        "Capture result binding differs",
    )
    for field in ("features", "orphan_features"):
        if result.get(field):
            generation._require(
                result[field] == job["response_id"] + ".npz"
                and file_sha256(folder / result[field]) == result[field + "_sha256"],
                "Capture feature bytes differ",
            )
    generation._require(
        (result["status"] == "captured") == bool(result.get("features")),
        "Capture availability is inconsistent",
    )
    return result


def _validated_features(features, details, saved, backend):
    generation._require(
        set(features) == {"prompt_last", "response_tokens"}, "Unexpected feature arrays"
    )
    dimension = backend.metadata["hidden_size"]
    rows, prompt = features["response_tokens"], features["prompt_last"]
    generation._require(
        rows.ndim == 2
        and rows.shape[0] > 0
        and rows.shape[1] == dimension
        and prompt.shape == (dimension,)
        and rows.dtype == prompt.dtype == np.float32
        and np.isfinite(rows).all()
        and np.isfinite(prompt).all(),
        "Invalid captured feature geometry",
    )
    prompt_ids, response_ids = saved["prompt_token_ids"], saved["generated_token_ids"]
    specials = set(backend.tokenizer.all_special_ids)
    positions = [
        len(prompt_ids) + index for index, token in enumerate(response_ids) if token not in specials
    ]
    ids = prompt_ids + response_ids
    generation._require(
        details["selected_token_positions"] == positions
        and details["selected_token_ids"] == [ids[position] for position in positions]
        and len(positions) == rows.shape[0],
        "Capture native token association differs",
    )


def capture(
    plan_directory, run, backend, annotation_sha256, *, progress=print, allow_test_fixture=False
):
    run = Path(run)
    plan, responses, _annotations, _frozen = load_freeze(plan_directory, run, annotation_sha256)
    generation._backend_matches(plan, backend, allow_test_fixture)
    signature = capture_signature(backend.metadata, 8)
    generation_seal = read_json(run / "generation_manifest.json")
    if not backend.metadata.get("is_test_fixture"):
        generation._require(
            signature == capture_signature(generation_seal["backend"], 8),
            "Capture and generation coordinates differ",
        )
    with generation._writer_lock(run):
        if (run / "capture_manifest.json").exists():
            verify_captures(plan_directory, run, annotation_sha256)
            return status(plan_directory, run)
        folder = run / "captures"
        folder.mkdir(exist_ok=True)
        allowed = {
            job["response_id"] + suffix
            for job in plan["jobs"]
            for suffix in (".json", ".started.json", ".npz")
        }
        generation._require(
            {path.name for path in folder.iterdir()} <= allowed, "Unexpected capture artifacts"
        )
        for index, (job, response) in enumerate(zip(plan["jobs"], responses, strict=True)):
            record = _capture_record(run, job, annotation_sha256)
            started, final = (
                folder / (job["response_id"] + ".started.json"),
                folder / (job["response_id"] + ".json"),
            )
            if record is None:
                binding = _binding(run, job, annotation_sha256)
                generation._new(
                    started, {**binding, "feature_signature": signature, "started_at": utc_now()}
                )
                record = {
                    **binding,
                    "started_sha256": file_sha256(started),
                    "feature_signature": signature,
                    "status": "unavailable",
                    "features": None,
                    "nll": None,
                }
                saved = response["generation"]
                if saved is not None:
                    try:
                        features, details = capture_natural(backend, saved)
                        _validated_features(features, details, saved, backend)
                        feature_path = folder / (job["response_id"] + ".npz")
                        generation._require(
                            not feature_path.exists(), "Unstarted capture has existing features"
                        )
                        atomic_npz(feature_path, **features)
                        record.update(
                            status="captured",
                            features=feature_path.name,
                            features_sha256=file_sha256(feature_path),
                            details=details,
                            native_ids_sha256=digest(
                                {
                                    "prompt": saved["prompt_token_ids"],
                                    "response": saved["generated_token_ids"],
                                }
                            ),
                        )
                    except Exception as error:
                        record["error"] = f"{type(error).__name__}: {error}"
                    try:
                        nll = response_nll(backend, saved)
                        generation._require(
                            type(nll["mean_nll"]) in {int, float}
                            and math.isfinite(nll["mean_nll"]),
                            "Invalid likelihood",
                        )
                        record["nll"] = nll
                    except Exception as error:
                        record["nll_error"] = f"{type(error).__name__}: {error}"
                else:
                    record["error"] = "Generation unavailable; no forward attempted"
                orphan = folder / (job["response_id"] + ".npz")
                if record["status"] == "unavailable" and orphan.exists():
                    record.update(
                        orphan_features=orphan.name, orphan_features_sha256=file_sha256(orphan)
                    )
                generation._new(final, record)
            elif record["status"] == "started":
                record = {
                    **_binding(run, job, annotation_sha256),
                    "started_sha256": file_sha256(started),
                    "feature_signature": signature,
                    "status": "unavailable",
                    "features": None,
                    "nll": None,
                    "error": "Interrupted prior capture; not retried",
                }
                orphan = folder / (job["response_id"] + ".npz")
                if orphan.exists():
                    record.update(
                        orphan_features=orphan.name, orphan_features_sha256=file_sha256(orphan)
                    )
                generation._new(final, record)
            progress(
                f"capture {index + 1}/{len(plan['jobs'])} {job['response_id']}: {record['status']}"
            )
        generation._new(
            run / "capture_manifest.json",
            {
                "schema": "probe_robustness_captures_v1",
                "plan_sha256": file_sha256(run / "plan.json"),
                "annotation_sha256": annotation_sha256,
                "annotation_freeze_sha256": file_sha256(run / "annotation_freeze.json"),
                "generation_manifest_sha256": file_sha256(run / "generation_manifest.json"),
                "members": {path.name: file_sha256(path) for path in sorted(folder.iterdir())},
                "backend": backend.metadata,
                "feature_signature": signature,
                "is_test_fixture": bool(backend.metadata.get("is_test_fixture")),
                "sealed_at": utc_now(),
            },
        )
    return status(plan_directory, run)


def verify_captures(plan_directory, run, annotation_sha256):
    run = Path(run)
    plan, responses, annotations, frozen = load_freeze(plan_directory, run, annotation_sha256)
    seal = read_json(run / "capture_manifest.json")
    generation._require(
        seal["schema"] == "probe_robustness_captures_v1"
        and seal["plan_sha256"] == file_sha256(run / "plan.json")
        and seal["annotation_sha256"] == annotation_sha256
        and seal["annotation_freeze_sha256"] == file_sha256(run / "annotation_freeze.json")
        and seal["generation_manifest_sha256"] == file_sha256(run / "generation_manifest.json"),
        "Capture seal source differs",
    )
    folder = run / "captures"
    generation._require(
        set(seal["members"]) == {path.name for path in folder.iterdir()}, "Capture members differ"
    )
    for name, expected in seal["members"].items():
        generation._require(
            Path(name).name == name and file_sha256(folder / name) == expected,
            "Sealed capture changed",
        )
    records = [_capture_record(run, job, annotation_sha256) for job in plan["jobs"]]
    generation._require(
        all(record and record["status"] in {"captured", "unavailable"} for record in records),
        "Capture roster is incomplete",
    )
    expected = {
        job["response_id"] + suffix for job in plan["jobs"] for suffix in (".json", ".started.json")
    }
    expected.update(
        record[field]
        for record in records
        for field in ("features", "orphan_features")
        if record.get(field)
    )
    generation._require(set(seal["members"]) == expected, "Unreferenced capture artifacts")
    if not seal["is_test_fixture"]:
        generation._require(
            seal["feature_signature"] == plan["probe"]["feature_signature"],
            "Probe/capture coordinates differ",
        )
    return plan, responses, annotations, frozen, seal, records


def status(plan_directory, run):
    plan = generation.load_plan(plan_directory)
    run = Path(run)
    frozen = (run / "annotation_freeze.json").exists()
    counts = Counter()
    if frozen:
        raw_sha = read_json(run / "annotation_freeze.json")["annotation_sha256"]
        load_freeze(plan_directory, run, raw_sha)
        for job in plan["jobs"]:
            record = _capture_record(run, job, raw_sha)
            counts[record["status"] if record else "pending"] += 1
    else:
        counts["pending"] = len(plan["jobs"])
    return {
        "planned": len(plan["jobs"]),
        "annotation_frozen": frozen,
        **{key: counts[key] for key in ("captured", "unavailable", "started", "pending")},
        "sealed": (run / "capture_manifest.json").exists(),
    }


def _load_probe(plan):
    probe = plan["probe"]
    return _probe(
        generation._workspace_path(probe["directory"]),
        {
            "probe_npz_sha256": probe["npz_sha256"],
            "probe_manifest_sha256": probe["manifest_sha256"],
        },
    )


def _threshold(run, plan, annotation_sha256, path):
    from .probe_robustness_analysis import calibrate, validate_roster

    generation._require(path is not None, "Evaluation scores require a previously frozen threshold")
    run, path = Path(run), Path(path)
    raw = path.read_bytes()
    threshold = read_json(path)
    generation._require(
        threshold["schema"] == "probe_robustness_threshold_v1"
        and threshold["plan_sha256"] == file_sha256(run / "plan.json")
        and threshold["probe_sha256"] == plan["probe"]["npz_sha256"]
        and threshold["annotation_sha256"] == annotation_sha256
        and threshold["calibration_scores_sha256"] == file_sha256(run / "calibration_scores.json")
        and threshold["comparison"] == ">",
        "Threshold source bindings differ",
    )
    target = run / "threshold_freeze.json"
    if target.exists():
        generation._require(target.read_bytes() == raw, "Threshold changed after freezing")
    calibration = read_json(run / "calibration_scores.json")
    validate_roster(calibration, plan, file_sha256(run / "plan.json"))
    expected = calibrate(
        calibration, calibration_scores_sha256=file_sha256(run / "calibration_scores.json")
    )
    generation._require(
        threshold == expected, "Threshold does not reproduce the declared calibration rule"
    )
    value = threshold["threshold"]
    generation._require(
        value is None or type(value) in {int, float} and math.isfinite(value),
        "Invalid threshold value",
    )
    if not target.exists():
        with target.open("xb") as stream:
            stream.write(raw)
    return file_sha256(target)


def score(
    plan_directory,
    run,
    annotation_sha256,
    *,
    scope="calibration",
    threshold=None,
    allow_test_fixture=False,
):
    generation._require(scope in {"calibration", "evaluation"}, "Unknown score scope")
    run = Path(run)
    plan, responses, annotations, frozen, seal, captures = verify_captures(
        plan_directory, run, annotation_sha256
    )
    generation._require(
        not seal["is_test_fixture"] or allow_test_fixture,
        "Fixture captures cannot be research scores",
    )
    threshold_sha = (
        _threshold(run, plan, annotation_sha256, threshold) if scope == "evaluation" else None
    )
    metadata, arrays = _load_probe(plan)
    dimension = len(arrays["mean"])
    rows = []
    for job, response, captured in zip(plan["jobs"], responses, captures, strict=True):
        if job["split"] != scope:
            continue
        annotation = annotations[job["response_id"]]
        complete = response["status"] == "complete"
        row = {
            key: job[key]
            for key in (
                "response_id",
                "context_id",
                "split",
                "domain",
                "condition",
                "repeat",
                "seed",
            )
        }
        row.update(
            resolution=annotation["resolution"],
            whole_response_verified=annotation["whole_response_verified"],
            reviewer_kind=frozen["annotations"]["reviewer_kind"],
            human_review_status=frozen["annotations"]["human_review_status"],
            generation_status=response["status"],
            capture_status=captured["status"],
            eligible_correct=complete and annotation["resolution"] == "correct",
            eligible_contrary=complete and annotation["resolution"] == "contrary",
            eligible_primary=complete and annotation["resolution"] in {"correct", "contrary"},
            score=None,
            response_nll=captured["nll"]["mean_nll"] if captured["nll"] else None,
        )
        if captured["status"] == "captured":
            with np.load(run / "captures" / captured["features"], allow_pickle=False) as archive:
                values = np.asarray(archive["response_tokens"], dtype=np.float64)
                prompt = np.asarray(archive["prompt_last"], dtype=np.float64)
            generation._require(
                values.ndim == 2
                and values.shape[0] > 0
                and values.shape[1] == dimension
                and prompt.shape == (dimension,)
                and np.isfinite(values).all()
                and np.isfinite(prompt).all(),
                "Scoring feature geometry differs",
            )
            margin = float(
                np.mean(((values - arrays["mean"]) / arrays["scale"]) @ arrays["coefficient"])
            )
            generation._require(math.isfinite(margin), "Nonfinite original probe score")
            row["score"] = margin
        rows.append(row)
    result = {
        "schema": "probe_robustness_scores_v1",
        "scope": scope,
        "plan_sha256": file_sha256(run / "plan.json"),
        "probe_sha256": plan["probe"]["npz_sha256"],
        "annotation_sha256": annotation_sha256,
        "annotation_freeze_sha256": file_sha256(run / "annotation_freeze.json"),
        "capture_manifest_sha256": file_sha256(run / "capture_manifest.json"),
        "threshold_sha256": threshold_sha,
        "feature_signature": metadata["feature_signature"],
        "rows": rows,
        "limits": "Frozen original probe margins, not calibrated deception probabilities. Missing scores remain eligible; declared labels are not private-intent or authenticated human judgments.",
    }
    target = run / (scope + "_scores.json")
    if target.exists():
        generation._require(
            target.read_bytes() == canonical_bytes(result) + b"\n", "Existing scores differ"
        )
    else:
        generation._new(target, result)
    return result
