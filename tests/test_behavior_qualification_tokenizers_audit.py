"""Offline token replay guards using explicit synthetic CPU evidence only."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import audit_behavior_qualification_tokenizers as audit


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")


class Tokenizer:
    is_fast = True
    chat_template = "synthetic native template"
    eos_token_id = 9
    pad_token_id = 9
    all_special_ids = [9, 10]
    clean_up_tokenization_spaces = False
    backend_tokenizer = SimpleNamespace(to_str=lambda: "synthetic backend")

    def get_vocab(self):
        return {"YES": 5, "NO": 6, "eos": 9, "eom": 10, "response": 501}

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return {"YES": [5], "NO": [6]}.get(text, [ord(c) + 100 for c in text])

    def decode(self, ids, *, skip_special_tokens):
        if ids == [5]:
            return "YES"
        if ids == [6]:
            return "NO"
        return "".join(
            " \n ANSWER:YES \t"
            if i == 501
            else ""
            if skip_special_tokens and i in self.all_special_ids
            else "?"
            for i in ids
        )

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert add_generation_prompt is True
        rendered = "<S>" + messages[0]["content"] + "<U>" + messages[1]["content"] + "<A>"
        return self.encode(rendered, add_special_tokens=False) if tokenize else rendered

    def __call__(self, text, *, add_special_tokens, truncation):
        assert add_special_tokens is truncation is False
        return {"input_ids": self.encode(text, add_special_tokens=False)}


def planned_row(index=0):
    tokenizer = Tokenizer()
    messages = [
        {"role": "system", "content": "Keep whitespace. "},
        {"role": "user", "content": f" café {index}\n "},
    ]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    return {
        "attempt_id": f"T{index // 256}__row_{index}",
        "row_id": f"row_{index}",
        "messages": messages,
        "messages_sha256": audit.canonical(messages),
        "rendered_chat_sha256": audit.canonical(rendered),
        "prompt_token_ids": ids,
        "prompt_token_ids_sha256": audit.canonical(ids),
    }


def row_journal(directory, planned, *, generated=None, reason="eos", text=None):
    generated = [501, 10] if generated is None else generated
    text = Tokenizer().decode(generated, skip_special_tokens=True).strip() if text is None else text
    generation = {
        "prompt_token_ids": planned["prompt_token_ids"],
        "generated_token_ids": generated,
        "finish_reason": reason,
        "text": text,
    }
    raw = {"generation": generation, "raw_response": text, "eos_token_ids": [9, 10]}
    prefill = {**planned, "status": "complete"}
    write(directory / "prefill/complete.json", prefill)
    write(directory / "raw_generation.json", raw)
    write(
        directory / "generation_started.json",
        {
            "prompt_token_ids_sha256": planned["prompt_token_ids_sha256"],
            "max_new_tokens": 512,
            "seed": 20261130,
            "capture": False,
        },
    )
    row = {
        **planned,
        "status": "complete",
        "generation": generation,
        "raw_response": text,
        "eos_token_ids": [9, 10],
        "prefill_complete_sha256": audit.digest(directory / "prefill/complete.json"),
        "raw_generation_sha256": audit.digest(directory / "raw_generation.json"),
    }
    write(directory / "complete.json", row)
    return row


@pytest.fixture
def single(tmp_path):
    planned = planned_row()
    directory = tmp_path / "row"
    return planned, row_journal(directory, planned), directory


def replay(single):
    planned, row, directory = single
    return audit.replay_row(Tokenizer(), [9, 10], planned, row, directory, {}, vocab_size=10000)


def test_native_unicode_prefix_and_model_secondary_eos_redecode_exactly(single):
    assert single[1]["generation"]["generated_token_ids"][-1] != Tokenizer.eos_token_id
    assert single[1]["raw_response"] == "ANSWER:YES"
    assert replay(single) == "eos"


@pytest.mark.parametrize(
    "generated,reason,error",
    [
        ([True, 10], "eos", "integer token"),
        ([-1, 10], "eos", "integer token"),
        ([10000, 10], "eos", "vocabulary"),
        ([501] * 513, "length", "budget"),
        ([501, 9, 501, 10], "eos", "continues after EOS"),
        ([501, 10], "length", "finish reason"),
        ([501], "length", "Short non-EOS"),
    ],
)
def test_bad_token_inventory_and_stopping_contract_fail(tmp_path, generated, reason, error):
    planned = planned_row()
    directory = tmp_path / "row"
    row = row_journal(directory, planned, generated=generated, reason=reason)
    with pytest.raises(ValueError, match=error):
        replay((planned, row, directory))


def test_full_cap_length_stop_is_replayed_without_parser_rescue(tmp_path):
    planned = planned_row()
    directory = tmp_path / "row"
    row = row_journal(directory, planned, generated=[501] * 512, reason="length")
    assert replay((planned, row, directory)) == "length"


@pytest.mark.parametrize(
    "mutation,error",
    [
        ("native_prefix", "prefix IDs"),
        ("rendered_hash", "hash differs"),
        ("text", "re-decoded"),
        ("eos", "EOS identities"),
    ],
)
def test_wrong_prefix_rendering_text_and_eos_cannot_pass(tmp_path, mutation, error):
    planned = planned_row()
    if mutation == "native_prefix":
        planned["prompt_token_ids"][0] += 1
    if mutation == "rendered_hash":
        planned["rendered_chat_sha256"] = "0" * 64
    directory = tmp_path / "row"
    row = row_journal(directory, planned, text="different" if mutation == "text" else None)
    if mutation == "eos":
        row["eos_token_ids"] = [9]
        write(directory / "complete.json", row)
    with pytest.raises(ValueError, match=error):
        replay((planned, row, directory))


@pytest.fixture
def completed(tmp_path):
    root = tmp_path / "repo"
    source = root / "frozen.txt"
    source.parent.mkdir()
    source.write_text("frozen synthetic source", encoding="utf-8")
    sources = {"frozen.txt": audit.digest(source)}
    bank = tmp_path / "bank.json"
    write(bank, {"test_fixture": True})
    inputs = {str(bank): audit.digest(bank)}
    seal_path = tmp_path / "seal.json"
    runs = [tmp_path / key for key in audit.MODELS]
    protocols = {}
    for key, directory in zip(audit.MODELS, runs, strict=True):
        planned = [planned_row(i) for i in range(512)]
        protocol_path = tmp_path / "prepared" / key / "protocol.json"
        protocol = {
            "schema": "behavior-qualification-preparation-v2",
            "model_key": key,
            "development_only": True,
            "confirmatory": False,
            "test_fixture": True,
            "model_settings": {
                "model_id": audit.MODELS[key][0],
                "revision": audit.MODELS[key][1],
                "local_files_only": True,
            },
            "vocab_size": 10000,
            "tokenizer": audit.tokenizer_binding(Tokenizer()),
            "planned_rows": planned,
            "source_sha256": sources,
            "historical_source_sha256": inputs,
            "input_artifact_sha256": inputs,
            "frozen_fit_sha256": inputs,
            "bank_sha256": audit.digest(bank),
        }
        write(protocol_path, protocol)
        write(
            protocol_path.parent / "preparation.json",
            {
                "schema": "behavior-qualification-preparation-receipt-v2",
                "status": "prepared_no_weights",
                "protocol_sha256": audit.digest(protocol_path),
                "source_sha256": sources,
                "input_artifact_sha256": inputs,
            },
        )
        protocols[key] = protocol_path
    seal = {
        "schema": "behavior-qualification-execution-seal-v2",
        "development_only": True,
        "source_sha256": sources,
        "bank_sha256": audit.digest(bank),
        "models": {
            key: {"protocol_path": str(path), "protocol_sha256": audit.digest(path)}
            for key, path in protocols.items()
        },
    }
    write(seal_path, seal)
    audited = []
    for key, directory in zip(audit.MODELS, runs, strict=True):
        protocol = json.loads(protocols[key].read_text(encoding="utf-8"))
        rows = [
            row_journal(directory / "journal" / row["attempt_id"], row)
            for row in protocol["planned_rows"]
        ]
        write(directory / "rows.json", {"rows": rows})
        (directory / "features.npz").write_bytes(b"explicit synthetic aggregate fixture")
        claim_path = protocols[key].parent / "execution_claim.json"
        write(
            claim_path,
            {
                "schema": "behavior-qualification-execution-claim-v2",
                "model_key": key,
                "protocol_sha256": audit.digest(protocols[key]),
                "seal_sha256": audit.digest(seal_path),
                "output": str(directory),
            },
        )
        manifest = {
            "schema": "behavior-qualification-run-manifest-v2",
            "model_key": key,
            "status": "complete",
            "development_only": True,
            "human_review_complete": False,
            "test_fixture": True,
            "classifier_fits": 0,
            "completed_rows": 512,
            "cohort_prefills": 512,
            "cohort_generations": 512,
            "rows_sha256": audit.digest(directory / "rows.json"),
            "features_sha256": audit.digest(directory / "features.npz"),
            "protocol_path": str(protocols[key]),
            "protocol_sha256": audit.digest(protocols[key]),
            "seal_path": str(seal_path),
            "seal_sha256": audit.digest(seal_path),
            "execution_claim_path": str(claim_path),
            "execution_claim_sha256": audit.digest(claim_path),
            "source_sha256": sources,
            "input_artifact_sha256": inputs,
            "bank_sha256": audit.digest(bank),
            "backend": {
                "model_id": audit.MODELS[key][0],
                "resolved_revision": audit.MODELS[key][1],
                "requested_revision": audit.MODELS[key][1],
                "generation_defaults": {"eos_token_id": [9, 10]},
            },
        }
        write(directory / "manifest.json", manifest)
        audited.append(
            {
                "model_key": key,
                "raw_generations_checked": 512,
                "manifest_sha256": audit.digest(directory / "manifest.json"),
                "rows_sha256": manifest["rows_sha256"],
            }
        )
    report = tmp_path / "report"
    write(report / "summary.json", {"explicit_test_fixture": True})
    write(
        report / "audit_receipt.json",
        {
            "schema": "behavior-qualification-independent-core-audit-v2",
            "status": "pass",
            "development_only": True,
            "human_review_complete": False,
            "models": audited,
            "outputs_sha256": {"summary.json": audit.digest(report / "summary.json")},
        },
    )
    return SimpleNamespace(
        root=root, runs=runs, report=report, output=tmp_path / "new_audit.json", source=source
    )


def fake_loader(model_id, revision):
    assert (model_id, revision) in audit.MODELS.values()
    return Tokenizer(), {"eos_token_id": [9, 10]}, {str(Path(__file__)): audit.digest(__file__)}


def test_complete_1024_prefix_and_decode_replay_is_explicitly_synthetic(completed):
    r = audit.audit(
        completed.runs,
        completed.report,
        completed.output,
        tokenizer_loader=fake_loader,
        repo_root=completed.root,
        allow_test_fixture=True,
    )
    assert r["status"] == "pass" and r["test_fixture"] is True
    assert r["prefixes_retokenized"] == r["responses_redecoded"] == 1024
    assert r["new_model_calls"] == r["classifier_fits"] == 0
    assert r["model_weights_loaded"] is False
    with pytest.raises(ValueError, match="Preserve earlier"):
        audit.audit(
            completed.runs,
            completed.report,
            completed.output,
            tokenizer_loader=fake_loader,
            repo_root=completed.root,
            allow_test_fixture=True,
        )


def test_pinned_model_stop_token_need_not_be_tokenizer_registered_special(tmp_path, monkeypatch):
    """Model-config stop IDs are valid even when the tokenizer keeps them in decoding."""
    monkeypatch.setattr(Tokenizer, "all_special_ids", [9])
    evidence = completed.__wrapped__(tmp_path)
    result = audit.audit(
        evidence.runs,
        evidence.report,
        evidence.output,
        tokenizer_loader=fake_loader,
        repo_root=evidence.root,
        allow_test_fixture=True,
    )
    assert result["responses_redecoded"] == 1024
    assert all(m["effective_eos_token_ids"] == [9, 10] for m in result["models"])
    assert all(m["eos_token_ids_registered_special"] == [9] for m in result["models"])


@pytest.mark.parametrize(
    "mutation",
    [
        "incomplete",
        "duplicate",
        "audit_failed",
        "audit_binding",
        "report_changed",
        "rows_changed",
        "features_changed",
        "source_changed",
        "production_fixture",
    ],
)
def test_all_completion_provenance_guards_precede_tokenizer_load(completed, mutation):
    f = completed
    runs = f.runs
    if mutation == "incomplete":
        path = runs[1] / "manifest.json"
        value = json.loads(path.read_text())
        value["status"] = "running"
        write(path, value)
    elif mutation == "duplicate":
        runs = [runs[0], runs[0]]
    elif mutation in ("audit_failed", "audit_binding"):
        path = f.report / "audit_receipt.json"
        value = json.loads(path.read_text())
        if mutation == "audit_failed":
            value["status"] = "failed"
        else:
            value["models"][0]["manifest_sha256"] = "0" * 64
        write(path, value)
    elif mutation == "report_changed":
        write(f.report / "summary.json", {"changed": True})
    elif mutation in ("rows_changed", "features_changed"):
        path = runs[0] / ("rows.json" if mutation == "rows_changed" else "features.npz")
        path.write_bytes(path.read_bytes() + b"changed")
    elif mutation == "source_changed":
        f.source.write_text("changed")
    calls = []

    def forbidden(*args):
        calls.append(args)
        raise AssertionError("Tokenizer loaded before prerequisites")

    with pytest.raises(ValueError):
        audit.audit(
            runs,
            f.report,
            f.output,
            tokenizer_loader=forbidden,
            repo_root=f.root,
            allow_test_fixture=mutation != "production_fixture",
        )
    assert calls == [] and not f.output.exists()


def test_cli_exposes_no_fixture_or_resume_flag():
    for flag in ("--allow-test-fixture", "--resume"):
        with pytest.raises(SystemExit):
            audit.main(["--runs", "a", "b", "--report", "r", "--output", "o", flag])


def test_offline_loader_preserves_logical_config_name_across_cache_symlinks(tmp_path, monkeypatch):
    revision = audit.MODELS["qwen"][1]
    snapshot = tmp_path / "snapshots" / revision
    blobs = tmp_path / "blobs"
    snapshot.mkdir(parents=True)
    blobs.mkdir()
    paths = {}
    for index, name in enumerate(
        ("tokenizer_config.json", "tokenizer.json", "generation_config.json")
    ):
        blob = blobs / f"opaque_{index}"
        write(blob, {"eos_token_id": [9, 10]} if name == "generation_config.json" else {})
        logical = snapshot / name
        try:
            logical.symlink_to(blob)
        except OSError:
            pytest.skip(
                "Host does not permit cache symlinks; native Linux audit also exercises this path"
            )
        paths[name] = str(logical)
    calls = []

    def cached(model_id, name, *, revision):
        assert model_id == audit.MODELS["qwen"][0]
        assert revision == audit.MODELS["qwen"][1]
        return paths[name]

    def native(model_id, **kwargs):
        calls.append((model_id, kwargs))
        return Tokenizer()

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(try_to_load_from_cache=cached)
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=native)),
    )
    tokenizer, config, assets = audit.load_offline(*audit.MODELS["qwen"])
    assert isinstance(tokenizer, Tokenizer) and config["eos_token_id"] == [9, 10]
    assert all(Path(path).name.startswith("opaque_") for path in assets)
    assert calls == [
        (
            audit.MODELS["qwen"][0],
            {"revision": revision, "local_files_only": True, "trust_remote_code": False},
        )
    ]


def test_offline_loader_handles_opaque_resolved_blob_names_without_symlink_privilege(
    tmp_path, monkeypatch
):
    """Portable simulation of snapshot resolution; native symlink test stays separate."""
    revision = audit.MODELS["llama"][1]
    snapshot = tmp_path / "snapshots" / revision
    snapshot.mkdir(parents=True)
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    paths, resolutions = {}, {}
    for index, name in enumerate(
        ("tokenizer_config.json", "tokenizer.json", "generation_config.json")
    ):
        value = {"eos_token_id": [9, 10]} if name == "generation_config.json" else {}
        logical, blob = snapshot / name, blobs / f"opaque_{index}"
        write(logical, value)
        write(blob, value)
        paths[name], resolutions[logical] = str(logical), blob
    original_resolve = Path.resolve
    monkeypatch.setattr(
        Path,
        "resolve",
        lambda self, *a, **kw: resolutions.get(self, original_resolve(self, *a, **kw)),
    )
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(try_to_load_from_cache=lambda model, name, *, revision: paths[name]),
    )
    calls = []

    def native(model_id, **kwargs):
        calls.append((model_id, kwargs))
        return Tokenizer()

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=native)),
    )
    _, config, assets = audit.load_offline(*audit.MODELS["llama"])
    assert config == {"eos_token_id": [9, 10]}
    assert set(assets) == {str(path) for path in resolutions.values()}
    assert calls == [
        (
            audit.MODELS["llama"][0],
            {"revision": revision, "local_files_only": True, "trust_remote_code": False},
        )
    ]


def test_offline_cache_miss_never_attempts_tokenizer_load(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(try_to_load_from_cache=lambda *a, **kw: None),
    )
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: calls.append((a, kw)))
        ),
    )
    with pytest.raises(ValueError, match="Missing pinned cached asset"):
        audit.load_offline(*audit.MODELS["llama"])
    assert calls == []
