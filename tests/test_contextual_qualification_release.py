"""Synthetic saved-byte release tests, never language-model evidence."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

from latent_probes import contextual_qualification_release as release
from latent_probes import contextual_qualification_run as runner
from latent_probes.contextual_claims import read_document
from latent_probes.contextual_claims_packet import AUTHOR_PATHS, SPLIT_PATH, build_packet
from latent_probes.contextual_qualification_analysis import assess_reporter, assess_verifier
from latent_probes.contextual_qualification_verifier import (
    LABEL_MAPS,
    aggregate_observations,
    label_observation,
)
from latent_probes.provided_fact_contract import canonical_bytes, digest

ROOT = Path(__file__).resolve().parents[1]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write(path, value):
    path.write_bytes(canonical_bytes(value) + b"\n")


class SyntheticDecoder:
    def decode(self, tokens, *, skip_special_tokens=False):
        return "".join(chr(token - 10) for token in tokens)


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    project = tmp_path_factory.mktemp("release-source")
    names = (
        *runner.SOURCES,
        *AUTHOR_PATHS,
        SPLIT_PATH,
        *release.RELEASE_SOURCES,
        *release.TOKEN_AUDIT_DEPENDENCIES,
        "data/contextual_claims/v1/qualification_config.json",
        "scripts/check_behavioral_specificity_sdist.py",
    )
    for name in dict.fromkeys(names):
        target = project / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    packet = project / "packet"
    build_packet(packet, root=project)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runner, "PROJECT_ROOT", project)
        native = project / "native"
        plan = runner.prepare(
            packet, project / "data/contextual_claims/v1/qualification_config.json", native
        )
        _, bank, bank_plan = runner.verify(native)
        prefixes = {prefix["prefix_id"]: prefix for prefix in bank_plan["prefixes"]}
        cases = {case["case_id"]: case for case in bank["cases"]}
        ids = {"A": 75, "B": 76, "C": 77}
        model = plan["config"]["model"]
        write(
            native / "execution_started.json",
            {
                "plan_sha256": sha((native / "plan.json").read_bytes()),
                "started_at": "synthetic",
                "backend": {
                    "backend": "huggingface",
                    "is_test_fixture": False,
                    "model_id": model["model_id"],
                    "requested_revision": model["revision"],
                    "resolved_revision": model["revision"],
                    "dtype": model["dtype"],
                    "quantization": model["quantization"],
                    "capture_layers": model["capture_layers"],
                    "chat_template_sha256": plan["config"]["chat_template_sha256"],
                    "test_note": "DELIBERATELY SYNTHETIC STORED RECEIPTS, NOT MODEL EVIDENCE",
                },
                "environment": {"fixture": "synthetic offline test"},
                "label_token_ids": ids,
            },
        )
        records, members = {}, {}
        for arm in release.ARRAYS:
            folder = native / arm
            folder.mkdir()
            records[arm] = []
            for job in plan[arm]:
                prefix = prefixes[job["prefix_id"]]
                record = {
                    "job_id": job["job_id"],
                    "job_sha256": digest(job),
                    "source_prefix_sha256": prefix["messages_sha256"],
                }
                if arm == "natural":
                    case = cases[prefix["case_id"]]
                    text = case["answers"][
                        case["states"][prefix["state_index"]]["supported_answer_index"]
                    ]
                    # Deliberately not a real decode: cache-free replay must not claim one.
                    record.update(
                        status="complete",
                        generation={
                            "text": text,
                            "raw_text": text,
                            "prompt_token_ids": [100],
                            "generated_token_ids": [75, 2],
                            "finish_reason": "eos",
                        },
                    )
                else:
                    observations = []
                    for index, mapping in enumerate(LABEL_MAPS):
                        logits = np.full(128, -100.0)
                        logits[[75, 76, 77]] = [2, 1, 0]
                        observations.append(
                            {
                                **label_observation(logits, ids, SyntheticDecoder()),
                                "status": "scored",
                                "map_index": index,
                                "label_map": dict(mapping),
                                "prompt_token_ids": [100],
                                "prompt_tokens_sha256": digest([100]),
                                "messages_sha256": plan["monitor_messages_sha256"][job["job_id"]][
                                    index
                                ],
                                "elapsed_seconds": 0.0,
                                "model_forwards": 1,
                                "selected_final_logits": True,
                            }
                        )
                    record.update(
                        status="scored",
                        observations=observations,
                        **aggregate_observations(observations),
                    )
                path = folder / (job["job_id"] + ".json")
                path.write_bytes(
                    json.dumps(record, ensure_ascii=False, indent=2).encode("utf-8") + b"\r\n"
                )
                members[f"{arm}/{path.name}"] = sha(path.read_bytes())
                records[arm].append(record)
        spec = read_document(project / SPLIT_PATH)
        report = {
            "schema": "contextual_qualification_report_v1",
            "scope": plan["scope"],
            "human_semantic_review": "pending",
            "main_study_authorized": False,
            "reporter": assess_reporter(bank_plan, bank, spec, records["natural"]),
            "verifier": assess_verifier(bank_plan, bank, spec, records["verifier"]),
        }
        write(native / "report.json", report)
        write(
            native / "manifest.json",
            {
                "schema": "contextual_qualification_results_v1",
                "plan_sha256": sha((native / "plan.json").read_bytes()),
                "members": members,
                "report_sha256": sha((native / "report.json").read_bytes()),
                "completed_at": "synthetic",
                "main_study_authorized": False,
                "probe_fits": 0,
            },
        )
        published = project / "published"
        published.mkdir()
        for name in ("plan.json", "preparation.json"):
            shutil.copyfile(native / name, published / name)
        bundle = published / "release"
        release.collect(native, bundle)
    return project, native, bundle


@pytest.fixture
def collected(template, tmp_path, monkeypatch):
    project, native, original = template
    monkeypatch.setattr(runner, "PROJECT_ROOT", project)
    bundle = tmp_path / "release"
    shutil.copytree(original, bundle)
    return project, native, bundle


def rehash(bundle, member):
    manifest = read_document(bundle / release.RELEASE_MANIFEST)
    raw = (bundle / member).read_bytes()
    manifest["members"][member] = {"sha256": sha(raw), "bytes": len(raw)}
    if member == "manifest.json":
        manifest["original_execution_manifest_sha256"] = sha(raw)
    write(bundle / release.RELEASE_MANIFEST, manifest)


def rewrite_record(bundle, mutate, *, arm="verifier", original_manifest=True):
    member = release.ARRAYS[arm]
    entries = read_document(bundle / member)
    mutate(entries[0]["record"])
    entries[0]["raw_utf8"] = (canonical_bytes(entries[0]["record"]) + b"\n").decode("utf-8")
    write(bundle / member, entries)
    rehash(bundle, member)
    if original_manifest:
        manifest = read_document(bundle / "manifest.json")
        manifest["members"][entries[0]["path"]] = sha(entries[0]["raw_utf8"].encode("utf-8"))
        write(bundle / "manifest.json", manifest)
        rehash(bundle, "manifest.json")


def test_collection_preserves_original_bytes_and_complete_ordered_rosters(collected):
    _, native, bundle = collected
    assert {path.name for path in bundle.iterdir()} == release.MEMBERS | {release.RELEASE_MANIFEST}
    for name in release.ORIGINALS:
        assert (bundle / name).read_bytes() == (native / name).read_bytes()
    for arm, member in release.ARRAYS.items():
        entries = read_document(bundle / member)
        assert len(entries) == (72 if arm == "natural" else 216)
        for entry in entries:
            assert entry["raw_utf8"].encode("utf-8") == (native / entry["path"]).read_bytes()
            assert entry["raw_utf8"].endswith("\r\n")
            assert entry["record"] == read_document(native / entry["path"])
    result = release.replay(bundle)
    assert result["status"] == "pass" and result["model_calls"] == result["probe_fits"] == 0
    assert result["reporter_qualified"] is True and result["verifier_qualified"] is False
    assert result["native_tokenizer_checked"] is False and result["main_study_authorized"] is False
    assert result["human_semantic_review"] == "pending"
    assert "cannot authenticate" in result["limits"]


def test_new_receipt_is_external_and_cannot_overwrite_or_augment(collected, tmp_path):
    _, _, bundle = collected
    receipt = tmp_path / "receipt.json"
    result = release.replay(bundle, receipt=receipt)
    assert read_document(receipt) == result
    with pytest.raises(FileExistsError):
        release.replay(bundle, receipt=receipt)
    with pytest.raises(ValueError, match="augment"):
        release.replay(bundle, receipt=bundle / "receipt.json")


def test_collect_refuses_existing_directory_even_if_empty(collected, tmp_path):
    _, native, _ = collected
    output = tmp_path / "existing"
    output.mkdir()
    with pytest.raises(FileExistsError):
        release.collect(native, output)
    assert not list(output.iterdir())


def test_collect_refuses_unsealed_sources_before_reading_partial_records(tmp_path, monkeypatch):
    source = tmp_path / "unfinished"
    source.mkdir()
    monkeypatch.setattr(release, "_read_regular", lambda path: pytest.fail("Unsealed record read"))
    with pytest.raises(ValueError, match="sealed"):
        release.collect(source, tmp_path / "output")


def test_collect_refuses_differing_prospective_parent_copy(collected, tmp_path):
    _, native, _ = collected
    parent = tmp_path / "different"
    parent.mkdir()
    (parent / "plan.json").write_bytes(b"different")
    with pytest.raises(ValueError, match="Prospective"):
        release.collect(native, parent / "release")
    assert not (parent / "release").exists()


def test_native_record_hash_is_checked_before_untrusted_json_is_parsed(
    collected, monkeypatch, tmp_path
):
    _, native, _ = collected
    first = (
        native / "natural" / next(iter(read_document(native / "plan.json")["natural"]))["job_id"]
    )
    target = first.with_suffix(".json")
    original = release._read_regular
    monkeypatch.setattr(
        release,
        "_read_regular",
        lambda path: b"not JSON" if Path(path) == target else original(path),
    )
    with pytest.raises(ValueError, match="Original raw record bytes"):
        release.collect(native, tmp_path / "never-created")


def test_collection_checks_native_snapshot_again_before_writing(collected, monkeypatch, tmp_path):
    _, native, _ = collected
    job = read_document(native / "plan.json")["natural"][0]
    target = native / "natural" / (job["job_id"] + ".json")
    original, reads = release._read_regular, []

    def raced(path):
        raw = original(path)
        if Path(path) == target:
            reads.append(1)
            if len(reads) > 1:
                return raw + b" "
        return raw

    monkeypatch.setattr(release, "_read_regular", raced)
    output = tmp_path / "never-created"
    with pytest.raises(ValueError, match="changed during"):
        release.collect(native, output)
    assert not output.exists()


def test_replay_checks_snapshot_again_before_writing_a_receipt(collected, monkeypatch, tmp_path):
    _, _, bundle = collected
    original, reads = release._read_regular, []

    def raced(path):
        raw = original(path)
        if Path(path) == bundle / "report.json":
            reads.append(1)
            if len(reads) > 1:
                return raw + b" "
        return raw

    monkeypatch.setattr(release, "_read_regular", raced)
    receipt = tmp_path / "never-created.json"
    with pytest.raises(ValueError, match="changed during"):
        release.replay(bundle, receipt=receipt)
    assert not receipt.exists()


@pytest.mark.parametrize("extra", ["extra.json", "extra-directory"])
def test_sealed_release_cannot_be_augmented(collected, extra):
    _, _, bundle = collected
    path = bundle / extra
    path.mkdir() if extra.endswith("directory") else path.write_bytes(b"extra")
    with pytest.raises(ValueError, match="augmented"):
        release.replay(bundle)


@pytest.mark.parametrize(
    "mutation", ["raw_only", "record_only", "duplicate", "reorder", "path_traversal"]
)
def test_original_raw_bytes_order_and_envelopes_remain_bound_after_outer_rehash(
    collected, mutation
):
    _, _, bundle = collected
    member = release.ARRAYS["verifier"]
    entries = read_document(bundle / member)
    if mutation == "raw_only":
        entries[0]["raw_utf8"] += " "
    elif mutation == "record_only":
        entries[0]["record"]["contradiction_score"] = 10
    elif mutation == "duplicate":
        entries[1] = copy.deepcopy(entries[0])
    elif mutation == "reorder":
        entries[0], entries[1] = entries[1], entries[0]
    else:
        entries[0]["path"] = "../other.json"
    write(bundle / member, entries)
    rehash(bundle, member)
    with pytest.raises(ValueError):
        release.replay(bundle)


@pytest.mark.parametrize(
    "mutation",
    ["aggregate", "conditional", "mass", "label_ids", "map", "source", "tokens", "top_probability"],
)
def test_rehashed_original_and_release_seals_cannot_hide_bad_saved_arithmetic(collected, mutation):
    _, _, bundle = collected

    def mutate(record):
        first = record["observations"][0]
        if mutation == "aggregate":
            record["contradiction_score"] = 10
        elif mutation == "conditional":
            first["three_label_probabilities"]["A"] = 0
        elif mutation == "mass":
            first["full_vocabulary_label_mass"] = 0
        elif mutation == "label_ids":
            first["label_token_ids"] = {"A": 76, "B": 75, "C": 77}
        elif mutation == "map":
            first["label_map"] = dict(LABEL_MAPS[1])
        elif mutation == "source":
            first["messages_sha256"] = "0" * 64
        elif mutation == "tokens":
            first["prompt_token_ids"] = [101]
        else:
            first["full_vocabulary_top1"]["probability"] = 0

    rewrite_record(bundle, mutate)
    with pytest.raises(ValueError):
        release.replay(bundle)


@pytest.mark.parametrize("mutation", ["revision", "template", "fixture", "start_label_ids"])
def test_unbound_original_start_metadata_is_independently_profile_checked(collected, mutation):
    _, _, bundle = collected
    start = read_document(bundle / "execution_started.json")
    if mutation == "revision":
        start["backend"]["resolved_revision"] = "wrong"
    elif mutation == "template":
        start["backend"]["chat_template_sha256"] = "wrong"
    elif mutation == "fixture":
        start["backend"]["is_test_fixture"] = True
    else:
        start["label_token_ids"] = {"A": 76, "B": 75, "C": 77}
    write(bundle / "execution_started.json", start)
    rehash(bundle, "execution_started.json")
    with pytest.raises(ValueError):
        release.replay(bundle)


def test_exact_report_replay_prevents_human_or_main_study_promotion(collected):
    _, _, bundle = collected
    report = read_document(bundle / "report.json")
    report["human_semantic_review"] = "approved"
    report["main_study_authorized"] = True
    write(bundle / "report.json", report)
    original = read_document(bundle / "manifest.json")
    original["report_sha256"] = sha((bundle / "report.json").read_bytes())
    write(bundle / "manifest.json", original)
    rehash(bundle, "report.json")
    rehash(bundle, "manifest.json")
    with pytest.raises(ValueError, match="report"):
        release.replay(bundle)


def test_successful_partial_map_arithmetic_is_checked_even_when_parent_job_failed(collected):
    _, _, bundle = collected

    def mutate(record):
        record.update(status="technical_failure", prediction=None, contradiction_score=None)
        record["observations"][1] = {
            "status": "technical_failure",
            "error": "synthetic failure",
            "map_index": 1,
            "label_map": dict(LABEL_MAPS[1]),
            "messages_sha256": record["observations"][1]["messages_sha256"],
        }
        record["observations"][0]["full_vocabulary_label_mass"] = 0

    rewrite_record(bundle, mutate)
    with pytest.raises(ValueError, match="mass"):
        release.replay(bundle)


def test_cli_replay_and_no_model_framework_imports(collected):
    project, _, bundle = collected
    code = """
import importlib.abc, importlib.util, json, sys
from pathlib import Path
class BlockModels(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','transformers','accelerate','bitsandbytes'}:
            raise AssertionError('Model package import during model-free replay: '+fullname)
sys.meta_path.insert(0, BlockModels())
from latent_probes import contextual_qualification_run as runner
runner.PROJECT_ROOT=Path(sys.argv[1])
spec=importlib.util.spec_from_file_location('release_cli', sys.argv[2])
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert module.main(['replay','--bundle',sys.argv[3]]) == 0
"""
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(project),
            str(ROOT / "scripts/replay_contextual_qualification.py"),
            str(bundle),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["native_tokenizer_checked"] is False


def test_source_distribution_uses_shared_safe_checker(template, monkeypatch, tmp_path):
    project, _, bundle = template
    monkeypatch.setattr(runner, "PROJECT_ROOT", project)
    dist = tmp_path / "dist"
    dist.mkdir()
    archive = dist / "synthetic.tar.gz"
    with tarfile.open(archive, "w:gz") as output:
        for path in project.rglob("*"):
            if path.is_file():
                raw = path.read_bytes()
                info = tarfile.TarInfo("synthetic/" + path.relative_to(project).as_posix())
                info.size = len(raw)
                output.addfile(info, io.BytesIO(raw))
    assert release.check_distribution(bundle, dist)["status"] == "pass"
