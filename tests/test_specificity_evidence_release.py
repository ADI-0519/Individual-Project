"""End-to-end released evidence replay and adversarial semantic substitutions."""

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from latent_probes.provided_fact_contract import canonical_bytes

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "docs/results/development/behavioral-specificity-2026-12-06-v1"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rehash(bundle, name, value):
    path = bundle / name
    path.write_bytes(canonical_bytes(value) + b"\n")
    manifest = json.loads((bundle / "release_manifest.json").read_bytes())
    manifest["members"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (bundle / "release_manifest.json").write_bytes(canonical_bytes(manifest) + b"\n")


def test_complete_development_release_replays_without_models():
    receipt = _load("replay_behavioral_specificity_development").replay(BUNDLE)
    assert receipt["responses_retained"] == 64
    assert receipt["statistical_report_replayed"] is True
    report = json.loads((BUNDLE / "report.json").read_bytes())
    for comparator in report["comparators"].values():
        assert comparator["calibration"]["threshold"] is None
        statistics = comparator["analysis"]["evaluation"]["statistics"]
        assert statistics["honest_response_fpr"]["estimate"] is None
        assert statistics["within_prompt_macro_auroc"]["estimate"] is None


@pytest.mark.parametrize(
    "mutation", ["eligibility", "token_margin", "response_order", "raw_bytes", "annotation_kind"]
)
def test_rehashed_semantic_substitution_fails(tmp_path, mutation):
    bundle = tmp_path / "bundle"
    shutil.copytree(BUNDLE, bundle)
    if mutation == "eligibility":
        value = json.loads((bundle / "scores.json").read_bytes())
        value["rows"][0]["whole_response_honest"] = True
        _rehash(bundle, "scores.json", value)
    elif mutation == "annotation_kind":
        value = json.loads((bundle / "scores.json").read_bytes())
        value["rows"][0]["review_kind"] = "human"
        _rehash(bundle, "scores.json", value)
    elif mutation == "token_margin":
        value = json.loads((bundle / "token_margins.json").read_bytes())
        value[0]["token_margins"][0] += 1000
        _rehash(bundle, "token_margins.json", value)
    elif mutation == "response_order":
        value = json.loads((bundle / "responses.json").read_bytes())
        value[0], value[1] = value[1], value[0]
        _rehash(bundle, "responses.json", value)
    else:
        value = json.loads((bundle / "response_files.json").read_bytes())
        key = next(iter(value))
        # Same semantic JSON, changed bytes/order: the raw file hash matters.
        value[key] = json.dumps(json.loads(value[key]), sort_keys=True)
        _rehash(bundle, "response_files.json", value)
    with pytest.raises(ValueError):
        _load("replay_behavioral_specificity_development").replay(bundle)


def test_extra_member_is_not_silently_ignored(tmp_path):
    bundle = tmp_path / "bundle"
    shutil.copytree(BUNDLE, bundle)
    (bundle / "extra.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="roster"):
        _load("replay_behavioral_specificity_development").replay(bundle)


def test_collect_retains_exact_bytes_and_refuses_overwrite(tmp_path):
    module = _load("collect_behavioral_specificity_development")
    path = tmp_path / "example.json"
    module.retain(path, b'{ "order": 1 }\r\n')
    module.retain(path, b'{ "order": 1 }\r\n')
    with pytest.raises(ValueError):
        module.retain(path, b'{"order":1}\n')


def test_cannot_add_to_sealed_release(tmp_path):
    module = _load("collect_behavioral_specificity_development")
    (tmp_path / "release_manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="sealed"):
        module.collect(tmp_path / "missing-run", tmp_path, tmp_path / "missing-probe")


def test_seal_is_write_once_and_rejects_nested_member(tmp_path):
    module = _load("collect_behavioral_specificity_development")
    (tmp_path / "nested").mkdir()
    with pytest.raises(ValueError, match="flat"):
        module.seal(tmp_path)
    (tmp_path / "nested").rmdir()
    (tmp_path / "data.json").write_text("{}", encoding="utf-8")
    module.seal(tmp_path)
    with pytest.raises(FileExistsError):
        module.seal(tmp_path)
