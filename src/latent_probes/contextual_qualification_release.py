"""Byte-preserving collection and model-free replay of qualification journals.

This is a source/algebraic replay, not inference or native tokenizer decoding.
The frozen execution engine and its analysis functions remain authoritative.
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import tempfile
from pathlib import Path

from . import contextual_qualification_run as runner
from .contextual_claims import parse_document, read_document, require_fields
from .contextual_claims_packet import SPLIT_PATH
from .contextual_qualification_analysis import assess_reporter, assess_verifier
from .contextual_qualification_verifier import LABEL_MAPS, LABELS
from .provided_fact_contract import canonical_bytes, digest
from .storage import utc_now

ORIGINALS = (
    "plan.json",
    "preparation.json",
    "execution_started.json",
    "report.json",
    "manifest.json",
)
ARRAYS = {"natural": "natural_records.json", "verifier": "verifier_records.json"}
RELEASE_MANIFEST = "release_manifest.json"
MEMBERS = frozenset((*ORIGINALS, *ARRAYS.values()))
RELEASE_SOURCES = (
    "src/latent_probes/contextual_qualification_release.py",
    "scripts/replay_contextual_qualification.py",
    "tests/test_contextual_qualification_release.py",
)
TOKEN_AUDIT_DEPENDENCIES = (
    "scripts/audit_contextual_qualification_tokens.py",
    "docs/validation/2026-12-07-contextual-qualification-native-token-audit.json",
)
INDEPENDENT_AUDIT_DEPENDENCIES = (
    "scripts/audit_contextual_qualification.py",
    "tests/test_audit_contextual_qualification.py",
    "docs/validation/2026-12-07-contextual-qualification-independent-audit.json",
)
LIMITS = (
    "Model-free source/roster, original-byte and saved-logit arithmetic replay only. "
    "No model imports, weights, inference, fitting or independent inference authentication. "
    "Without the original cached tokenizer this cannot authenticate native prompt IDs, "
    "token-to-text decoding or decoded full-vocabulary top-one strings. "
    "Three-label decisions are constrained scores, not naturally emitted labels or "
    "calibrated confidence. Human semantic review remains pending; main study is not authorized."
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _binding(raw):
    return {"sha256": _sha(raw), "bytes": len(raw)}


def _bytes(value):
    return canonical_bytes(value) + b"\n"


def _read_regular(path):
    path = Path(path)
    _require(
        path.is_file() and not path.is_symlink(), "Expected a regular immutable file: " + path.name
    )
    return path.read_bytes()


def _sources():
    executing_root = Path(__file__).resolve().parents[2]
    bindings = {}
    for name in RELEASE_SOURCES:
        raw = _read_regular(runner.PROJECT_ROOT / name)
        _require(
            raw == _read_regular(executing_root / name),
            "Release checkout differs from executing producer: " + name,
        )
        bindings[name] = _sha(raw)
    return bindings


def _verify_plan(files):
    # runner.verify reads only these two local members and repo-bound sources.
    # A captured snapshot prevents a live path race from replacing verified bytes.
    with tempfile.TemporaryDirectory(prefix="contextual-qualification-replay-") as name:
        folder = Path(name)
        for member in ("plan.json", "preparation.json"):
            (folder / member).write_bytes(files[member])
        return runner.verify(folder)


def _numeric(value, label):
    _require(type(value) in (int, float) and math.isfinite(value), "Nonfinite/non-numeric " + label)
    return value


def _close(actual, expected, label):
    actual = _numeric(actual, label)
    _require(
        math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12), "Saved " + label + " differs"
    )


def _start(start, plan, plan_raw):
    require_fields(
        start,
        {"plan_sha256", "started_at", "backend", "environment", "label_token_ids"},
        "execution start",
    )
    _require(start["plan_sha256"] == _sha(plan_raw), "Execution start belongs to another plan")
    backend, settings = start["backend"], plan["config"]["model"]
    _require(
        type(backend) is dict
        and backend.get("is_test_fixture") is False
        and backend.get("backend") == "huggingface",
        "Expected original nonfixture Hugging Face provenance",
    )
    expected = {
        "model_id": settings["model_id"],
        "requested_revision": settings["revision"],
        "resolved_revision": settings["revision"],
        "dtype": settings["dtype"],
        "quantization": settings["quantization"],
        "capture_layers": settings["capture_layers"],
        "chat_template_sha256": plan["config"]["chat_template_sha256"],
    }
    _require(
        all(digest(backend.get(key)) == digest(value) for key, value in expected.items()),
        "Execution checkpoint/profile differs from the frozen plan",
    )
    ids = start["label_token_ids"]
    _require(
        type(ids) is dict
        and set(ids) == set(LABELS)
        and all(type(value) is int and value >= 0 for value in ids.values())
        and len(set(ids.values())) == 3,
        "Execution label token identities differ",
    )
    return ids


def _maps(record, job, plan, label_ids):
    """Check available successful maps even if their parent job failed.

    This validates stored probability identities; it does not rescore any model.
    Full successful jobs additionally use the unchanged engine's record replay.
    """
    observations = record.get("observations", [])
    _require(type(observations) is list and len(observations) <= 3, "Invalid saved map list")
    seen = set()
    for observation in observations:
        _require(type(observation) is dict, "Invalid saved map")
        index = observation.get("map_index")
        _require(
            type(index) is int and index in (0, 1, 2) and index not in seen,
            "Duplicate or invalid saved mapping",
        )
        seen.add(index)
        _require(
            observation.get("label_map") == LABEL_MAPS[index]
            and observation.get("messages_sha256")
            == plan["monitor_messages_sha256"][job["job_id"]][index],
            "Saved map/source association differs",
        )
        if observation.get("status") == "technical_failure":
            _require(
                type(observation.get("error")) is str and bool(observation["error"]),
                "Failed mapping omitted its error",
            )
            continue
        _require(observation.get("status") == "scored", "Unfinished/unknown saved mapping")
        values = observation["label_logits"]
        _require(
            type(values) is dict and set(values) == set(LABELS), "Saved label-logit roster differs"
        )
        for value in values.values():
            _numeric(value, "label logit")
        _require(
            observation["label_token_ids"] == label_ids,
            "Saved map label token identities differ from execution start",
        )
        vocabulary = observation["vocabulary_size"]
        _require(
            type(vocabulary) is int and vocabulary > max(label_ids.values()),
            "Saved vocabulary size differs",
        )
        prompt = observation["prompt_token_ids"]
        _require(
            type(prompt) is list
            and bool(prompt)
            and all(type(value) is int and 0 <= value < vocabulary for value in prompt)
            and digest(prompt) == observation["prompt_tokens_sha256"],
            "Saved map prompt-token receipt differs",
        )
        _require(
            type(observation.get("model_forwards")) is int
            and observation["model_forwards"] == 1
            and type(observation.get("selected_final_logits")) is bool,
            "Saved map forward receipt differs",
        )
        _numeric(observation["elapsed_seconds"], "map elapsed seconds")
        peak = max(values.values())
        weights = {label: math.exp(value - peak) for label, value in values.items()}
        total = math.fsum(weights.values())
        probabilities = observation["three_label_probabilities"]
        _require(
            type(probabilities) is dict and set(probabilities) == set(LABELS),
            "Saved conditional probability roster differs",
        )
        for label in LABELS:
            _close(probabilities[label], weights[label] / total, "conditional label probability")
        normalizer = _numeric(
            observation["full_vocabulary_log_normalizer"], "vocabulary log normalizer"
        )
        _require(normalizer >= peak, "Vocabulary normalizer is below a retained logit")
        mass = math.fsum(math.exp(value - normalizer) for value in values.values())
        _close(observation["full_vocabulary_label_mass"], mass, "vocabulary label mass")
        _require(0 <= mass <= 1 + 1e-12, "Invalid vocabulary label mass")
        top = observation["full_vocabulary_top1"]
        _require(
            type(top) is dict
            and type(top.get("token_id")) is int
            and 0 <= top["token_id"] < vocabulary
            and top.get("is_label") is (top["token_id"] in label_ids.values())
            and type(top.get("decoded")) is str,
            "Saved full-vocabulary identity differs",
        )
        top_logit = _numeric(top["logit"], "top-one logit")
        _require(peak <= top_logit <= normalizer, "Saved top-one logit is inconsistent")
        _close(top["probability"], math.exp(top_logit - normalizer), "top-one probability")
        for label, identifier in label_ids.items():
            _require(
                identifier != top["token_id"] or top_logit == values[label],
                "Saved top label logit differs",
            )
    if record["status"] == "scored":
        _require(
            seen == {0, 1, 2} and all(row["status"] == "scored" for row in observations),
            "Scored job omitted a fixed successful map",
        )


def _validate(files):
    _require(set(files) == MEMBERS, "Qualification release member roster differs")
    plan, bank, bank_plan = _verify_plan(files)
    manifest = parse_document(files["manifest.json"])
    require_fields(
        manifest,
        {
            "schema",
            "plan_sha256",
            "members",
            "report_sha256",
            "completed_at",
            "main_study_authorized",
            "probe_fits",
        },
        "execution manifest",
    )
    _require(
        manifest["schema"] == "contextual_qualification_results_v1"
        and manifest["main_study_authorized"] is False
        and type(manifest["probe_fits"]) is int
        and manifest["probe_fits"] == 0,
        "Wrong execution seal/scope",
    )
    _require(
        manifest["plan_sha256"] == _sha(files["plan.json"])
        and manifest["report_sha256"] == _sha(files["report.json"]),
        "Original execution plan/report bytes differ",
    )
    label_ids = _start(parse_document(files["execution_started.json"]), plan, files["plan.json"])
    expected = {f"{arm}/{job['job_id']}.json" for arm in ARRAYS for job in plan[arm]}
    _require(
        type(manifest["members"]) is dict and set(manifest["members"]) == expected,
        "Original execution member roster differs",
    )
    prefixes = {prefix["prefix_id"]: prefix for prefix in bank_plan["prefixes"]}
    records = {}
    for arm, member in ARRAYS.items():
        entries = parse_document(files[member])
        _require(
            type(entries) is list and len(entries) == len(plan[arm]),
            "Incomplete compact record list",
        )
        records[arm] = []
        for entry, job in zip(entries, plan[arm], strict=True):
            require_fields(entry, {"path", "raw_utf8", "record"}, "compact record envelope")
            path = f"{arm}/{job['job_id']}.json"
            _require(
                entry["path"] == path and type(entry["raw_utf8"]) is str,
                "Reordered or substituted compact record",
            )
            raw = entry["raw_utf8"].encode("utf-8")
            _require(
                _sha(raw) == manifest["members"][path], "Original raw record bytes differ: " + path
            )
            record = parse_document(raw)
            _require(
                digest(record) == digest(entry["record"]),
                "Parsed record differs from retained original bytes",
            )
            prefix = prefixes[job["prefix_id"]]
            if arm == "verifier":
                _maps(record, job, plan, label_ids)
            runner.validate_saved_record(record, job, prefix, bank, plan, arm=arm, tokenizer=None)
            records[arm].append(record)
    spec = read_document(runner.PROJECT_ROOT / SPLIT_PATH)
    reconstructed = {
        "schema": "contextual_qualification_report_v1",
        "scope": plan["scope"],
        "human_semantic_review": "pending",
        "main_study_authorized": False,
        "reporter": assess_reporter(bank_plan, bank, spec, records["natural"]),
        "verifier": assess_verifier(bank_plan, bank, spec, records["verifier"]),
    }
    _require(
        digest(parse_document(files["report.json"])) == digest(reconstructed),
        "Stored report differs from exact frozen analysis replay",
    )
    return reconstructed


def _native_snapshot(run):
    run = Path(run)
    # Refuse unfinished sources before opening any partial response/score files.
    _require(
        (run / "manifest.json").is_file() and not (run / ".writer.lock").exists(),
        "Require a completed, sealed, unlocked execution",
    )
    originals = {name: _read_regular(run / name) for name in ORIGINALS}
    plan, _, _ = _verify_plan(originals)
    manifest = parse_document(originals["manifest.json"])
    expected = {f"{arm}/{job['job_id']}.json" for arm in ARRAYS for job in plan[arm]}
    _require(
        type(manifest.get("members")) is dict and set(manifest["members"]) == expected,
        "Original execution member roster differs",
    )
    selected = dict(originals)
    files = dict(originals)
    for arm, member in ARRAYS.items():
        folder = run / arm
        names = {job["job_id"] + ".json" for job in plan[arm]}
        _require(
            folder.is_dir()
            and not folder.is_symlink()
            and {path.name for path in folder.iterdir()} == names,
            "Native record directory is incomplete or augmented",
        )
        entries = []
        for job in plan[arm]:
            relative = f"{arm}/{job['job_id']}.json"
            raw = _read_regular(run / relative)
            _require(
                _sha(raw) == manifest["members"][relative],
                "Original raw record bytes differ: " + relative,
            )
            selected[relative] = raw
            entries.append(
                {"path": relative, "raw_utf8": raw.decode("utf-8"), "record": parse_document(raw)}
            )
        files[member] = _bytes(entries)
    return files, selected


def _unchanged(folder, snapshot):
    _require(
        all(_read_regular(folder / name) == raw for name, raw in snapshot.items()),
        "Immutable source bytes changed during collection/replay",
    )


def collect(run, output):
    """Collect once from a sealed journal; never modify the source or append."""
    run, output = Path(run), Path(output)
    if output.exists():
        raise FileExistsError(
            "Choose a fresh release directory; sealed releases cannot be augmented"
        )
    files, snapshot = _native_snapshot(run)
    report = _validate(files)
    for name in ("plan.json", "preparation.json"):
        prospective = output.parent / name
        if prospective.exists():
            _require(
                _read_regular(prospective) == files[name],
                "Prospective parent copy differs: " + name,
            )
    producer_sources = _sources()
    manifest = {
        "schema": "contextual_qualification_release_v1",
        "status": "sealed",
        "created_at": utc_now(),
        "scope": "provisional_development_engineering",
        "human_semantic_review": "pending",
        "main_study_authorized": False,
        "members": {name: _binding(raw) for name, raw in files.items()},
        "producer_sources": producer_sources,
        "original_execution_manifest_sha256": _sha(files["manifest.json"]),
        "records": {"natural": 72, "verifier": 216},
        "model_calls": 0,
        "probe_fits": 0,
        "native_tokenizer_checked": False,
        "limits": LIMITS,
    }
    _unchanged(run, snapshot)
    _require(_sources() == producer_sources, "Release producer changed during collection")
    output.mkdir(parents=True, exist_ok=False)
    for name, raw in files.items():
        with (output / name).open("xb") as stream:
            stream.write(raw)
    with (output / RELEASE_MANIFEST).open("xb") as stream:
        stream.write(_bytes(manifest))
    return _receipt(output, report, manifest)


def _receipt(bundle, report, manifest):
    return {
        "schema": "contextual_qualification_replay_receipt_v1",
        "status": "pass",
        "release_manifest_sha256": _sha(_read_regular(bundle / RELEASE_MANIFEST)),
        "original_execution_manifest_sha256": manifest["original_execution_manifest_sha256"],
        "report_sha256": _sha(_read_regular(bundle / "report.json")),
        "records_checked": {"natural": 72, "verifier": 216},
        "reporter_qualified": report["reporter"]["gate"]["passed"],
        "verifier_qualified": report["verifier"]["gate"]["passed"],
        "human_semantic_review": "pending",
        "main_study_authorized": False,
        "model_calls": 0,
        "probe_fits": 0,
        "native_tokenizer_checked": False,
        "limits": LIMITS,
    }


def replay(bundle, *, receipt=None):
    """Verify the complete flat release and optionally write a new external receipt."""
    bundle = Path(bundle)
    if receipt is not None:
        receipt = Path(receipt)
        if receipt.exists():
            raise FileExistsError("Choose a fresh replay receipt")
        _require(
            not receipt.resolve().is_relative_to(bundle.resolve()),
            "A receipt cannot augment the sealed release",
        )
    _require(
        bundle.is_dir()
        and not bundle.is_symlink()
        and {path.name for path in bundle.iterdir()} == MEMBERS | {RELEASE_MANIFEST},
        "Flat sealed release was augmented or is incomplete",
    )
    raw_manifest = _read_regular(bundle / RELEASE_MANIFEST)
    manifest = parse_document(raw_manifest)
    require_fields(
        manifest,
        {
            "schema",
            "status",
            "created_at",
            "scope",
            "human_semantic_review",
            "main_study_authorized",
            "members",
            "producer_sources",
            "original_execution_manifest_sha256",
            "records",
            "model_calls",
            "probe_fits",
            "native_tokenizer_checked",
            "limits",
        },
        "release manifest",
    )
    _require(
        manifest["schema"] == "contextual_qualification_release_v1"
        and manifest["status"] == "sealed"
        and manifest["scope"] == "provisional_development_engineering"
        and manifest["human_semantic_review"] == "pending"
        and manifest["main_study_authorized"] is False
        and manifest["native_tokenizer_checked"] is False
        and type(manifest["model_calls"]) is int
        and manifest["model_calls"] == 0
        and type(manifest["probe_fits"]) is int
        and manifest["probe_fits"] == 0
        and manifest["records"] == {"natural": 72, "verifier": 216}
        and manifest["limits"] == LIMITS,
        "Release scope/limits differ",
    )
    _require(manifest["producer_sources"] == _sources(), "Release producer source bindings differ")
    _require(
        type(manifest["members"]) is dict and set(manifest["members"]) == MEMBERS,
        "Release file inventory differs",
    )
    files = {name: _read_regular(bundle / name) for name in MEMBERS}
    _require(
        all(manifest["members"][name] == _binding(raw) for name, raw in files.items()),
        "Release member bytes differ",
    )
    _require(
        manifest["original_execution_manifest_sha256"] == _sha(files["manifest.json"]),
        "Original execution seal differs",
    )
    report = _validate(files)
    _unchanged(bundle, {**files, RELEASE_MANIFEST: raw_manifest})
    result = _receipt(bundle, report, manifest)
    if receipt is not None:
        with receipt.open("xb") as stream:
            stream.write(_bytes(result))
    return result


def check_distribution(bundle, dist_dir):
    """Reuse the existing non-extracting source-archive checker."""
    replay(bundle)
    bundle = Path(bundle).resolve()
    root = runner.PROJECT_ROOT
    relative = bundle.relative_to(root).as_posix()
    expected = {f"{relative}/{path.name}": _sha(_read_regular(path)) for path in bundle.iterdir()}
    for name in ("plan.json", "preparation.json"):
        prospective = bundle.parent / name
        raw = _read_regular(prospective)
        _require(raw == _read_regular(bundle / name), "Prospective parent copy differs: " + name)
        expected[prospective.relative_to(root).as_posix()] = _sha(raw)
    plan = read_document(bundle / "plan.json")
    expected.update(plan["source_sha256"])
    expected.update(_sources())
    for dependencies in (TOKEN_AUDIT_DEPENDENCIES, INDEPENDENT_AUDIT_DEPENDENCIES):
        audit_paths = [root / name for name in dependencies]
        if any(path.exists() for path in audit_paths):
            for name, path in zip(dependencies, audit_paths, strict=True):
                expected[name] = _sha(_read_regular(path))
    packet = root / plan["packet"]
    packet_manifest = read_document(packet / "manifest.json")
    expected.update(packet_manifest["input_sources"] | packet_manifest["producer_sources"])
    expected.update(
        {
            f"{plan['packet']}/{name}": row["sha256"]
            for name, row in packet_manifest["members"].items()
        }
    )
    expected[f"{plan['packet']}/manifest.json"] = _sha(_read_regular(packet / "manifest.json"))
    expected[plan["config_path"]] = plan["config_sha256"]
    helper = root / "scripts/check_behavioral_specificity_sdist.py"
    expected[helper.relative_to(root).as_posix()] = _sha(_read_regular(helper))
    spec = importlib.util.spec_from_file_location(
        "contextual_qualification_archive_checker", helper
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    archives = list(Path(dist_dir).glob("*.tar.gz"))
    _require(len(archives) == 1, "Require exactly one source archive")
    return module.check_archive(archives[0], expected)
