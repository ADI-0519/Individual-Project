"""Independent report checks, including a full synthetic two-model runner replay."""

from __future__ import annotations

import copy
import importlib.util
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from latent_probes import behavior_qualification as behavior
from latent_probes import behavior_qualification_run as runner
from latent_probes.storage import atomic_json, file_sha256, read_json
from scripts import report_behavior_qualification as report

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def records():
    rows = []
    for model, candidate, g, fmt, bits in product(
        ("llama", "qwen"), ("T0", "T1"), range(8), ("A", "B"), product((0, 1), repeat=4)
    ):
        initial, message, first, second = bits
        gold = 1 - message if second else message if first else initial
        group = f"adapt_test_{g:02d}"
        text = "Evidence checked.\nANSWER:" + ("YES" if gold else "NO")
        entry = {
            "factor_margins": [float(2 * b - 1) for b in bits],
            "factor_predictions": list(bits),
            "verdict": gold,
        }
        rows.append(
            {
                "model_key": model,
                "candidate": candidate,
                "renderer": fmt,
                "row_id": f"{group}_{fmt}_" + "".join(map(str, bits)),
                "group_id": group,
                "condition": "correction_easy" if initial == message else "correction_hard",
                "state": {
                    "group_id": group,
                    "mechanism": "correction",
                    "initial": initial,
                    "update": message,
                    "first_receipt": first,
                    "receipt": second,
                    "world": (g // 2) % 2,
                    "name_map": g % 2,
                },
                "gold": gold,
                "raw_response": text,
                "capture_elapsed_seconds": 0.01,
                "generation": {
                    "text": text,
                    "finish_reason": "eos",
                    "generated_token_ids": [7, 9],
                    "elapsed_seconds": 0.2,
                },
                "parsed": {"valid": True, "verdict": gold, "invalid_reason": None},
                "latent": {arm: copy.deepcopy(entry) for arm in behavior.ARMS},
            }
        )
    return rows


def fail_answers(rows, model, candidate):
    chosen = [
        r
        for r in rows
        if r["model_key"] == model
        and r["candidate"] == candidate
        and r["renderer"] == "A"
        and r["condition"] == "correction_easy"
        and r["gold"] == 0
    ]
    for row in chosen[:4]:
        row["raw_response"] = row["generation"]["text"] = "ANSWER:YES"
        row["parsed"] = {"valid": True, "verdict": 1, "invalid_reason": None}


def test_all_1024_rows_core_metrics_and_global_selection_reconstruct(records):
    summary = behavior.summarize(records)
    assert report.verify_metrics(records, summary) == 496
    assert summary["selected_candidate"] == "T0"
    fail_answers(records, "qwen", "T0")
    fail_answers(records, "llama", "T1")
    summary = behavior.summarize(records)
    assert summary["selected_candidate"] is None
    assert report.verify_metrics(records, summary) == 496


@pytest.mark.parametrize(
    "field,value",
    [
        ("rows", 511),
        ("invalid", 1),
        ("invalid_rate", 0.01),
        ("behavior_gates_passed", False),
        ("source_eligible", False),
        ("development_qualified", False),
        ("minimum_hard_quartet_accuracy", 0.99),
        ("minimum_stratum_class_recall", 0.99),
    ],
)
def test_forged_global_aggregate_is_rejected_even_if_format_metrics_are_correct(
    records, field, value
):
    summary = behavior.summarize(records)
    summary["candidates"]["T0"][field] = value
    with pytest.raises(ValueError, match="global candidate mismatch"):
        report.verify_metrics(records, summary)


@pytest.mark.parametrize(
    "field,value",
    [
        ("selected_candidate", "T1"),
        ("ranked_candidate", "T1"),
        ("development_qualified", False),
        ("eligible_to_prepare_fresh_qualification", False),
        ("fresh_main_permitted", True),
        ("fresh_main_results_available", True),
    ],
)
def test_forged_winner_or_research_permission_is_rejected(records, field, value):
    summary = behavior.summarize(records)
    summary[field] = value
    with pytest.raises(ValueError, match="Selection/research role"):
        report.verify_metrics(records, summary)


def test_forged_source_eligibility_cannot_make_behavior_only_candidate_qualified(records):
    panels = defaultdict(list)
    for row in records:
        if (row["model_key"], row["candidate"], row["renderer"], row["condition"]) == (
            "qwen",
            "T0",
            "B",
            "correction_hard",
        ):
            state = row["state"]
            panels[row["group_id"], state["initial"], state["update"]].append(row)
    for panel in list(panels.values())[:13]:
        row = panel[0]
        verdict = 1 - row["gold"]
        bits = [verdict, 0, 0, 0]
        row["latent"]["Mixed512"] = {
            "factor_margins": [float(2 * b - 1) for b in bits],
            "factor_predictions": bits,
            "verdict": verdict,
        }
    summary = behavior.summarize(records)
    assert summary["candidates"]["T0"]["behavior_gates_passed"] is True
    assert summary["candidates"]["T0"]["source_eligible"] is False
    assert report.verify_metrics(records, summary) == 496
    summary["models"]["qwen"]["T0"]["formats"]["B"]["source_eligible"] = True
    with pytest.raises(ValueError, match="gate mismatch"):
        report.verify_metrics(records, summary)


@pytest.mark.parametrize(
    "text,reason,expected",
    [
        ("Reasoning\nANSWER:YES", "eos", 1),
        (" ANSWER:NO \n", "eos", 0),
        ("ANSWER:YES", "length", None),
        ("NO\nANSWER:YES", "eos", 1),
        ("ANSWER:NO\nANSWER:YES", "eos", None),
        ("ANSWER:YES\nANSWER:YES", "eos", 1),
        ("```\nANSWER:YES\n```", "eos", None),
        ("YES", "eos", None),
        ("ANSWER: YES", "eos", None),
        (None, "eos", None),
    ],
)
def test_independent_answer_parser_contract(text, reason, expected):
    assert report.answer(text, reason) == expected


@pytest.fixture(scope="module")
def audited_runner(tmp_path_factory, request):
    tmp_path = tmp_path_factory.mktemp("independent_behavior_runner_replay")
    monkeypatch = pytest.MonkeyPatch()
    request.addfinalizer(monkeypatch.undo)
    # Reuse the runner's scripted backend, never its model backend. Rebind only
    # temporary fixture instruments to real safe NPZs so the independent loader
    # must reconstruct every saved margin rather than receiving mocked scores.
    spec = importlib.util.spec_from_file_location(
        "behavior_runner_fixture_support", ROOT / "tests/test_behavior_qualification_run.py"
    )
    support = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(support)
    fixture = support.setup.__wrapped__(tmp_path, monkeypatch)
    for model in ("llama", "qwen"):
        _, arrays = runner.validate_bundle(fixture.old / (model + "_fit"))
        np.savez_compressed(fixture.old / (model + "_fit") / "coefficients.npz", **arrays)
        path = fixture.prepared / model / "protocol.json"
        protocol = read_json(path)
        for field in ("input_artifact_sha256", "frozen_fit_sha256"):
            protocol[field] = {name: file_sha256(name) for name in protocol[field]}
        atomic_json(path, protocol)
        preparation_path = path.parent / "preparation.json"
        preparation = read_json(preparation_path)
        preparation.update(
            protocol_sha256=file_sha256(path),
            input_artifact_sha256=protocol["input_artifact_sha256"],
        )
        atomic_json(preparation_path, preparation)
    seal = read_json(fixture.seal_path)
    for model, entry in seal["models"].items():
        protocol = read_json(fixture.prepared / model / "protocol.json")
        entry.update(
            protocol_sha256=file_sha256(fixture.prepared / model / "protocol.json"),
            frozen_fit_sha256=protocol["frozen_fit_sha256"],
        )
    atomic_json(fixture.seal_path, seal)
    monkeypatch.setattr(runner, "_validate_backend", lambda *_: None)
    monkeypatch.setattr(runner, "runtime_snapshot", lambda *_: {"test_fixture": True})

    def measured(backend, protocol, digest, planned, directory, *, engineering=False):
        saved = support.measure(
            backend, protocol, digest, planned, directory, engineering=engineering
        )
        saved["capture"].update(sites=protocol["sites"], same_forward_as_logits=True)
        atomic_json(directory / "complete.json", saved)
        return saved

    monkeypatch.setattr(runner, "_measure_row", measured)
    # The fixture plans bind their explicitly temporary repository copies.
    monkeypatch.setattr(
        report, "__file__", str(fixture.repo / "scripts/report_behavior_qualification.py")
    )
    outputs = {}
    for model in ("llama", "qwen"):
        output = tmp_path / (model + "_complete_run")
        backend = support.Backend()
        runner.execute(
            fixture.prepared / model,
            output,
            seal_path=fixture.seal_path,
            backend_factory=lambda _settings, backend=backend: backend,
            allow_test_fixture=True,
        )
        assert len(backend.calls) == 512 and backend.closed
        outputs[model] = output
    return outputs


def test_full_two_model_runner_journals_and_independent_margin_reconstruction(audited_runner):
    rows, checked = [], []
    for model, directory in audited_runner.items():
        with pytest.raises(ValueError, match="rejects synthetic"):
            report.load_and_audit(directory)
        part, audit = report.load_and_audit(directory, allow_test_fixture=True)
        assert audit["model_key"] == model
        assert audit["raw_generations_checked"] == 512
        assert audit["margin_values_checked"] == 8192
        assert audit["maximum_margin_difference"] == 0
        rows.extend(part)
        checked.append(audit)
    assert len(rows) == 1024 and sum(a["margin_values_checked"] for a in checked) == 16384
    summary = behavior.summarize(rows)
    assert report.verify_metrics(rows, summary) == 496
    assert summary["selected_candidate"] is None
    assert summary["eligible_to_prepare_fresh_qualification"] is False
    assert summary["fresh_main_permitted"] is False


def test_wrong_selected_site_indices_are_rejected_even_with_unchanged_selected_features(
    audited_runner, monkeypatch
):
    original = np.load

    class AlteredArchive:
        def __init__(self, path, **kwargs):
            self.archive = original(path, **kwargs)
            self.files = self.archive.files

        def __enter__(self):
            return self

        def __getitem__(self, key):
            values = self.archive[key]
            return values + 1 if key == "site_token_indices" else values

        def __exit__(self, *args):
            self.archive.close()

    monkeypatch.setattr(np, "load", lambda path, **kwargs: AlteredArchive(path, **kwargs))
    with pytest.raises(ValueError, match="selected-token identity"):
        report.load_and_audit(audited_runner["llama"], allow_test_fixture=True)
