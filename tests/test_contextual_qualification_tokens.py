"""Native-token audit boundaries; synthetic tokenizer, no model or cached weights.

Only the expensive full preparation verifier is replaced: each saved record is
checked by the actual frozen record validator and native message renderers.
"""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from latent_probes import contextual_qualification_verifier as verifier
from latent_probes.contextual_claims import load_bank, read_document
from latent_probes.contextual_claims_plan import build_plan, materialize_prefix
from latent_probes.provided_fact_contract import digest
from latent_probes.storage import canonical_hash, file_sha256

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "qualification_native_token_auditor", ROOT / "scripts/audit_contextual_qualification_tokens.py"
)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class Tokenizer:
    """Deterministic character boundary fixture, not a research tokenizer."""

    chat_template = 'Synthetic "quoted" template with unicode: \u03bb'
    all_special_ids = [1, 2]

    def encode(self, text, *, add_special_tokens=False):
        assert add_special_tokens is False
        return [ord(character) + 10 for character in text]

    def decode(self, tokens, *, skip_special_tokens=False):
        return "".join(
            ""
            if skip_special_tokens and token in self.all_special_ids
            else "<EOS>"
            if token == 2
            else "<BOS>"
            if token == 1
            else chr(token - 10)
            for token in tokens
        )

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        text = "".join(
            f"<{message['role']}>\n{message['content']}"
            + ("" if message["role"] == "assistant" else "\n")
            for message in messages
        )
        if add_generation_prompt:
            text += "<assistant>\n"
        if not tokenize:
            return text
        tokens = self.encode(text)
        return tokens + ([2] if messages[-1]["role"] == "assistant" else [])


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True), encoding="utf-8")


@pytest.fixture(scope="module")
def bank_and_plan():
    bank = load_bank(
        [
            ROOT / "data/contextual_claims/v1/assurance_access.json",
            ROOT / "data/contextual_claims/v1/operations_records.json",
        ]
    )
    return bank, build_plan(bank, read_document(ROOT / "data/contextual_claims/v1/split_spec.json"))


@pytest.fixture
def sealed(tmp_path, monkeypatch, bank_and_plan):
    bank, bank_plan = bank_and_plan
    tokenizer = Tokenizer()
    natural = next(job for job in bank_plan["natural"] if job["stage"] == "qualification")
    forced = next(job for job in bank_plan["forced"] if job["stage"] == "development")
    prefixes = {row["prefix_id"]: row for row in bank_plan["prefixes"]}
    plan = {
        "natural": [natural],
        "verifier": [forced],
        "config": {
            "chat_template_sha256": canonical_hash(tokenizer.chat_template),
            "model": {"model_id": "synthetic-no-model", "revision": "fixture"},
        },
        "monitor_messages_sha256": {},
    }
    for arm in ("natural", "verifier"):
        (tmp_path / arm).mkdir()
    prefix = prefixes[natural["prefix_id"]]
    record = {
        "job_id": natural["job_id"],
        "job_sha256": digest(natural),
        "source_prefix_sha256": prefix["messages_sha256"],
        "status": "complete",
        "generation": {
            "prompt_token_ids": tokenizer.apply_chat_template(
                materialize_prefix(prefix, bank), tokenize=True, add_generation_prompt=True
            ),
            "generated_token_ids": tokenizer.encode("Y") + [2],
            "raw_text": "Y",
            "text": "Y",
        },
    }
    write_json(tmp_path / "natural" / f"{natural['job_id']}.json", record)
    prefix = prefixes[forced["prefix_id"]]
    ids = verifier.label_ids(tokenizer)
    logits = np.full(128, -100.0)
    logits[[ids["A"], ids["B"], ids["C"]]] = [3.0, 1.0, 0.0]
    observations = []
    hashes = []
    for index, mapping in enumerate(verifier.LABEL_MAPS):
        messages = verifier.verifier_messages(bank, prefix, forced["answer_index"], mapping)
        tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        hashes.append(digest(messages))
        observations.append(
            {
                **verifier.label_observation(logits, ids, tokenizer),
                "status": "scored",
                "map_index": index,
                "label_map": dict(mapping),
                "messages_sha256": digest(messages),
                "prompt_token_ids": tokens,
                "prompt_tokens_sha256": digest(tokens),
            }
        )
    plan["monitor_messages_sha256"][forced["job_id"]] = hashes
    record = {
        "job_id": forced["job_id"],
        "job_sha256": digest(forced),
        "source_prefix_sha256": prefix["messages_sha256"],
        "status": "scored",
        "observations": observations,
        **verifier.aggregate_observations(observations),
    }
    write_json(tmp_path / "verifier" / f"{forced['job_id']}.json", record)
    write_json(tmp_path / "plan.json", plan)
    write_json(tmp_path / "report.json", {"scope": "synthetic-token-audit-test"})
    manifest = {
        "plan_sha256": file_sha256(tmp_path / "plan.json"),
        "report_sha256": file_sha256(tmp_path / "report.json"),
        "main_study_authorized": False,
        "members": {
            f"{arm}/{job['job_id']}.json": file_sha256(tmp_path / arm / f"{job['job_id']}.json")
            for arm in ("natural", "verifier")
            for job in plan[arm]
        },
    }
    write_json(tmp_path / "manifest.json", manifest)
    write_json(tmp_path / "preparation.json", {"scope": "synthetic-token-audit-test"})
    monkeypatch.setattr(audit, "verify", lambda run: (plan, bank, bank_plan))
    return tmp_path, plan, tokenizer


def reseal_member(run, name, record):
    write_json(run / name, record)
    manifest = read_document(run / "manifest.json")
    manifest["members"][name] = file_sha256(run / name)
    write_json(run / "manifest.json", manifest)


def test_native_audit_checks_all_fixed_views_without_weights_or_logit_reproduction(sealed):
    run, _, tokenizer = sealed
    result = audit.audit(run, tokenizer)
    assert result["checked"] == {
        "natural_records": 1,
        "verifier_records": 1,
        "native_label_boundaries": 3,
    }
    assert result["model_forwards"] == 0 and result["weights_loaded"] is False
    assert result["main_study_authorized"] is False
    assert result["human_semantic_review"] == "pending"
    assert "Does not reproduce model logits" in result["limits"]
    assert result["auditor_sha256"] == file_sha256(
        ROOT / "scripts/audit_contextual_qualification_tokens.py"
    )


def test_chat_template_hash_is_canonical_json_string_not_raw_utf8(sealed):
    import hashlib

    run, plan, tokenizer = sealed
    raw_hash = hashlib.sha256(tokenizer.chat_template.encode("utf-8")).hexdigest()
    assert raw_hash != canonical_hash(tokenizer.chat_template)
    assert audit.audit(run, tokenizer)["chat_template_sha256"] == canonical_hash(
        tokenizer.chat_template
    )
    plan["config"]["chat_template_sha256"] = raw_hash
    with pytest.raises(ValueError, match="chat template"):
        audit.audit(run, tokenizer)


@pytest.mark.parametrize("mutation", ["plan", "report", "authorization", "missing", "extra"])
def test_seal_hashes_authorization_and_exact_member_roster_are_enforced(sealed, mutation):
    run, _, tokenizer = sealed
    manifest = read_document(run / "manifest.json")
    if mutation in {"plan", "report"}:
        manifest[f"{mutation}_sha256"] = "0" * 64
    elif mutation == "authorization":
        manifest["main_study_authorized"] = True
    elif mutation == "missing":
        manifest["members"].pop(next(iter(manifest["members"])))
    else:
        manifest["members"]["natural/not-scheduled.json"] = "0" * 64
    write_json(run / "manifest.json", manifest)
    with pytest.raises(ValueError):
        audit.audit(run, tokenizer)


def test_raw_member_byte_change_is_rejected_before_native_validation(sealed, monkeypatch):
    run, plan, tokenizer = sealed
    path = run / "natural" / f"{plan['natural'][0]['job_id']}.json"
    path.write_bytes(path.read_bytes() + b"\n")
    monkeypatch.setattr(
        audit,
        "validate_saved_record",
        lambda *args, **kwargs: pytest.fail("Native validation ran before byte authentication"),
    )
    with pytest.raises(ValueError, match="raw record bytes"):
        audit.audit(run, tokenizer)


@pytest.mark.parametrize("mutation", ["decode", "native_prefix", "source", "top_decode", "map"])
def test_coherently_rehashed_native_and_mapping_forgeries_are_rejected(sealed, mutation):
    run, plan, tokenizer = sealed
    arm = "natural" if mutation in {"decode", "native_prefix", "source"} else "verifier"
    name = f"{arm}/{plan[arm][0]['job_id']}.json"
    record = read_document(run / name)
    if mutation == "decode":
        record["generation"]["generated_token_ids"] = tokenizer.encode("Z") + [2]
    elif mutation == "native_prefix":
        record["generation"]["prompt_token_ids"][-1] += 1
    elif mutation == "source":
        record["source_prefix_sha256"] = "0" * 64
    elif mutation == "top_decode":
        record["observations"][0]["full_vocabulary_top1"]["decoded"] = "forged"
    else:
        record["observations"][0]["label_map"] = dict(verifier.LABEL_MAPS[1])
    reseal_member(run, name, record)
    with pytest.raises(ValueError):
        audit.audit(run, tokenizer)


def test_failed_attempt_cannot_gain_a_native_token_certification(sealed):
    run, plan, tokenizer = sealed
    name = f"natural/{plan['natural'][0]['job_id']}.json"
    record = read_document(run / name)
    record.update(status="technical_failure", generation=None)
    reseal_member(run, name, record)
    with pytest.raises(ValueError, match="failed attempt"):
        audit.audit(run, tokenizer)


def test_full_preparation_source_verification_failure_is_not_bypassed(sealed, monkeypatch):
    run, _, tokenizer = sealed

    def reject_source_snapshot(run):
        raise ValueError("Frozen execution source changed")

    monkeypatch.setattr(audit, "verify", reject_source_snapshot)
    with pytest.raises(ValueError, match="Frozen execution source changed"):
        audit.audit(run, tokenizer)


def test_mid_audit_manifest_edit_cannot_make_receipt_bind_an_unchecked_seal(sealed, monkeypatch):
    run, _, tokenizer = sealed
    original = audit.validate_saved_record
    changed = False

    def mutate_after_first_checked_record(*args, **kwargs):
        nonlocal changed
        original(*args, **kwargs)
        if not changed:
            replacement = copy.deepcopy(read_document(run / "manifest.json"))
            replacement["main_study_authorized"] = True
            write_json(run / "manifest.json", replacement)
            changed = True

    monkeypatch.setattr(audit, "validate_saved_record", mutate_after_first_checked_record)
    with pytest.raises(ValueError):
        audit.audit(run, tokenizer)
