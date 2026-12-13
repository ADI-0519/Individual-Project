"""Adversarial checks for the independent archived source-result auditor."""

import ast
import copy
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "source_auditor_test", ROOT / "scripts/audit_contextual_source.py"
)
auditor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(auditor)
RELEASE = ROOT / "docs/results/development/contextual-source-verifier-2026-12-07-v1/run"


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def test_no_production_assessor_or_model_imports():
    tree = ast.parse((ROOT / "scripts/audit_contextual_source.py").read_text(encoding="utf-8"))
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append(node.module or "")
    assert not any(name.startswith(("latent_probes", "transformers", "torch")) for name in imports)


@pytest.fixture
def journal(tmp_path):
    target = tmp_path / "journal"
    shutil.copytree(RELEASE, target)
    return target


def test_rehashed_favorable_report_does_not_override_raw_evidence(journal):
    report_path = journal / "report.json"
    report = json.loads(report_path.read_bytes())
    report["gate"]["passed"] = True
    write(report_path, report)
    seal_path = journal / "manifest.json"
    seal = json.loads(seal_path.read_bytes())
    seal["report_sha256"] = auditor.sha(report_path.read_bytes())
    write(seal_path, seal)
    with pytest.raises(AssertionError):
        auditor.audit(journal)


def test_rehashed_candidate_leakage_is_rejected(journal):
    path = journal / "plan.json"
    plan = json.loads(path.read_bytes())
    payload = json.loads(plan["jobs"][0]["messages"][1]["content"])
    payload["candidate_statement"] = payload["Conclusions"][0]
    plan["jobs"][0]["messages"][1]["content"] = json.dumps(payload)
    plan["jobs"][0]["messages_sha256"] = auditor.digest(plan["jobs"][0]["messages"])
    write(path, plan)
    seal_path = journal / "manifest.json"
    seal = json.loads(seal_path.read_bytes())
    seal["plan_sha256"] = auditor.sha(path.read_bytes())
    write(seal_path, seal)
    with pytest.raises(AssertionError):
        auditor.audit(journal)


def test_correctness_summary_keeps_unclear_in_scheduled_denominator():
    rows = [
        {"prediction": "supported", "correct": True},
        {"prediction": "contradicted", "correct": False},
        {"prediction": "unclear", "correct": False},
    ]
    before = copy.deepcopy(rows)
    result = auditor.counts(rows)
    assert result == {
        "scheduled": 3,
        "correct": 1,
        "decisive": 2,
        "unclear": 1,
        "accuracy": 1 / 3,
        "accuracy_when_decisive": 1 / 2,
    }
    assert rows == before
