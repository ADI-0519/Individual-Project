"""Authenticate saved qualification inputs and decodes using the cached tokenizer.

This does not load model weights or reproduce model logits. Run against the
original sealed run, separately from the portable tokenizer-free release replay.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from latent_probes.contextual_claims import parse_document
from latent_probes.contextual_qualification_run import validate_saved_record, verify
from latent_probes.contextual_qualification_verifier import (
    LABEL_MAPS,
    label_ids,
    validate_label_boundaries,
    verifier_messages,
)
from latent_probes.storage import canonical_hash


def audit(run, tokenizer):
    run = Path(run)
    snapshots = {
        run / name: (run / name).read_bytes()
        for name in ("plan.json", "preparation.json", "manifest.json", "report.json")
    }
    snapshots[Path(__file__)] = Path(__file__).read_bytes()
    plan, bank, bank_plan = verify(run)
    manifest = parse_document(snapshots[run / "manifest.json"])
    if (
        manifest["plan_sha256"] != hashlib.sha256(snapshots[run / "plan.json"]).hexdigest()
        or manifest["report_sha256"] != hashlib.sha256(snapshots[run / "report.json"]).hexdigest()
        or manifest["main_study_authorized"] is not False
    ):
        raise ValueError("Sealed run differs from its manifest")
    template_hash = canonical_hash(tokenizer.chat_template)
    if template_hash != plan["config"]["chat_template_sha256"]:
        raise ValueError("Cached native chat template differs")
    prefixes = {row["prefix_id"]: row for row in bank_plan["prefixes"]}
    expected_members = {
        f"{arm}/{job['job_id']}.json" for arm in ("natural", "verifier") for job in plan[arm]
    }
    if set(manifest["members"]) != expected_members:
        raise ValueError("Sealed record roster differs")
    tokens = label_ids(tokenizer)
    counts = {"natural_records": 0, "verifier_records": 0, "native_label_boundaries": 0}
    for arm in ("natural", "verifier"):
        for job in plan[arm]:
            name = f"{arm}/{job['job_id']}.json"
            raw = (run / name).read_bytes()
            snapshots[run / name] = raw
            if hashlib.sha256(raw).hexdigest() != manifest["members"][name]:
                raise ValueError("Sealed raw record bytes differ")
            record = parse_document(raw)
            # A failed attempt cannot authenticate a missing token/decode receipt.
            # This audit is for complete scored runs; replay retains failures.
            if record["status"] == "technical_failure":
                raise ValueError("Token audit cannot certify a failed attempt")
            prefix = prefixes[job["prefix_id"]]
            validate_saved_record(record, job, prefix, bank, plan, arm=arm, tokenizer=tokenizer)
            counts[f"{arm}_records"] += 1
            if arm == "verifier":
                for mapping in LABEL_MAPS:
                    validate_label_boundaries(
                        tokenizer,
                        verifier_messages(bank, prefix, job["answer_index"], mapping),
                        tokens,
                    )
                    counts["native_label_boundaries"] += 1
    verify(run)
    if any(path.read_bytes() != raw for path, raw in snapshots.items()):
        raise ValueError("Audit evidence or auditor changed during verification")
    return {
        "schema": "contextual_qualification_native_token_audit_v1",
        "status": "passed",
        "plan_sha256": hashlib.sha256(snapshots[run / "plan.json"]).hexdigest(),
        "results_manifest_sha256": hashlib.sha256(snapshots[run / "manifest.json"]).hexdigest(),
        "chat_template_sha256": template_hash,
        "model": plan["config"]["model"]["model_id"],
        "revision": plan["config"]["model"]["revision"],
        "label_token_ids": tokens,
        "checked": counts,
        "model_forwards": 0,
        "weights_loaded": False,
        "human_semantic_review": "pending",
        "main_study_authorized": False,
        "auditor_sha256": hashlib.sha256(snapshots[Path(__file__)]).hexdigest(),
        "limits": (
            "Authenticates cached native input IDs, label boundaries, generated token decodes "
            "and top-token decodes against saved bytes. Does not reproduce model logits, "
            "authenticate human semantic gold, or qualify the failed text verifier."
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Choose a new receipt path; existing evidence is never overwritten")
    plan, _, _ = verify(args.run)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        plan["config"]["model"]["model_id"],
        revision=plan["config"]["model"]["revision"],
        local_files_only=True,
    )
    receipt = audit(args.run, tokenizer)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(receipt, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
