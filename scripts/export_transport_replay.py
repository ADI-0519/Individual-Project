"""Export an audited, portable saved-score replay; no hidden representations."""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np

from latent_probes.storage import file_sha256, read_json, utc_now

ROOT = Path(__file__).resolve().parents[1]
SOURCE_NAMES = ("audit_transport.py", "audit_transport_prose.py")


def require(value, message):
    if not value:
        raise ValueError(message)


def load_script(name):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location("_transport_export_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compressed(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(data, compresslevel=9, mtime=0))


def compressed_json(path, value):
    compressed(
        path,
        (
            json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
        ).encode("utf-8"),
    )


def projected_rows(payload, replay):
    rows = []
    for row in payload["rows"]:
        copied = {field: row[field] for field in replay.ROW_FIELDS if field != "output_logits"}
        copied["output_logits"] = {
            field: row["output_logits"][field] for field in replay.OUTPUT_FIELDS
        }
        rows.append(copied)
    result = {"rows": rows, "answer_token_ids": payload["answer_token_ids"]}
    replay.safe_rows(result)
    return result


def projected_prose(payload, replay):
    result, parsed = [], []
    for row in payload["rows"]:
        copied = {
            field: row[field]
            for field in replay.RAW_FIELDS
            if field not in {"finish_reason", "generated_token_count"}
        }
        copied["finish_reason"] = row["record"]["finish_reason"]
        copied["generated_token_count"] = len(row["record"]["generated_token_ids"])
        require(set(copied) == replay.RAW_FIELDS, "Wrong raw prose projection")
        replay.safe_state(copied)
        result.append(copied)
        parsed.append({"journal_id": row["journal_id"], **row["parsed"]})
    return result, parsed


def code_snapshot(name, seal, output):
    path = ROOT / "scripts" / name
    matching = [
        digest
        for original, digest in seal["source_sha256"].items()
        if str(original).replace("\\", "/").endswith("/scripts/" + name)
    ]
    require(
        len(matching) == 1 and file_sha256(path) == matching[0],
        "Audited helper source no longer matches its independent seal",
    )
    (output / "code").mkdir(exist_ok=True)
    shutil.copyfile(path, output / "code" / name)
    return matching[0]


def finish_manifest(
    output, replay, *, code_sha256, qualification_sha256, fixture, native_references
):
    manifest = {
        "schema": replay.SCHEMA,
        "created_at": utc_now(),
        "test_fixture": fixture,
        "scope": replay.SCOPE,
        "new_model_calls": 0,
        "classifier_fits": 0,
        "audited_code_sha256": code_sha256,
        "qualification_result_sha256": qualification_sha256,
        "native_reference_sha256": native_references,
        "members": {
            p.relative_to(output).as_posix(): {"sha256": file_sha256(p), "bytes": p.stat().st_size}
            for p in sorted(output.rglob("*"))
            if p.is_file()
        },
    }
    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return manifest


def export(campaign, latent_audit, prose_audit, output, *, allow_test_fixture=False):
    campaign, output = Path(campaign).resolve(), Path(output).resolve()
    require(not output.exists(), "Preserve previous portable exports")
    reporter, replay = load_script("report_transport.py"), load_script("replay_transport.py")
    latent_audit, prose_audit = (
        reporter.audit_directory(latent_audit),
        reporter.audit_directory(prose_audit),
    )
    require(
        all(
            not output.is_relative_to(path) and not path.is_relative_to(output)
            for path in (campaign, latent_audit, prose_audit)
        ),
        "Replay output must be separate from native evidence",
    )
    state = reporter.campaign_gate(campaign, latent_audit, prose_audit)
    latent_receipt, prose_receipt, bindings = reporter.verified_audits(
        campaign, latent_audit, prose_audit, allow_test_fixture=allow_test_fixture
    )
    fixture = latent_receipt["test_fixture"] or prose_receipt["test_fixture"]
    require(not fixture or allow_test_fixture, "Public export rejects fixtures")
    qualification_path = Path(
        read_json(read_json(campaign / "prose/manifest.json")["protocol_path"])[
            "qualification_result_path"
        ]
    )
    qualification = qualification_path.parent
    native = {
        "state": state,
        "latent_audit_receipt": latent_receipt,
        "prose_audit_receipt": prose_receipt,
        "latent_reconstruction_seal": read_json(latent_audit / "reconstruction_seal.json"),
        "prose_reconstruction_seal": read_json(prose_audit / "reconstruction_seal.json"),
        "note": "Native feature arrays, exact prompts/tokens, fitted coefficients and full journals remain outside this bundle; absolute paths here are provenance strings only.",
    }
    output.mkdir(parents=True, exist_ok=False)
    try:
        code = {
            name: code_snapshot(
                name,
                native[
                    "latent_reconstruction_seal"
                    if name == "audit_transport.py"
                    else "prose_reconstruction_seal"
                ],
                output,
            )
            for name in SOURCE_NAMES
        }
        shutil.copyfile(ROOT / "scripts/replay_transport.py", output / "replay_transport.py")
        for key in ("llama", "qwen"):
            directory = output / "data" / key
            directory.mkdir(parents=True)
            capture = campaign / key
            payload = read_json(capture / "rows.json")
            require(payload.get("test_fixture") is fixture, "Capture fixture identity differs")
            projected = projected_rows(payload, replay)
            compressed_json(directory / "rows.json.gz", projected)
            score_path = campaign / (key + "_analysis") / "predictions.npz"
            replay.safe_scores(score_path, projected["rows"])
            shutil.copyfile(score_path, directory / "predictions.npz")
            with np.load(capture / "features.npz", allow_pickle=False) as arrays:
                require(
                    set(arrays.files)
                    == {"row_ids", "features", "output_margins", "strict_first_token_correct"},
                    "Unexpected native capture array inventory",
                )
                require(
                    arrays["row_ids"].tolist() == [row["row_id"] for row in projected["rows"]],
                    "Native output row order differs",
                )
                margins = arrays["output_margins"].copy()
                strict = arrays["strict_first_token_correct"].copy()
                require(
                    margins.dtype == np.float64
                    and margins.shape == (len(projected["rows"]),)
                    and np.isfinite(margins).all()
                    and strict.dtype == bool
                    and strict.shape == margins.shape,
                    "Only scalar output margins and strict decisions may be exported",
                )
                with (directory / "output.npz").open("xb") as stream:
                    np.savez_compressed(
                        stream,
                        output_margins=margins,
                        strict_first_token_correct=strict,
                    )
            compressed(
                output / "expected" / (key + ".json.gz"),
                (campaign / (key + "_analysis") / "results.json").read_bytes(),
            )
        parsed = []
        for phase, directory in (("qualification", qualification), ("fresh", campaign / "prose")):
            projection, decisions = projected_prose(read_json(directory / "rows.json"), replay)
            compressed_json(output / "data/prose" / (phase + ".json.gz"), projection)
            parsed += decisions
        compressed_json(output / "expected/prose_parsed.json.gz", parsed)
        compressed(
            output / "expected/prose.json.gz",
            (campaign / "prose_analysis/results.json").read_bytes(),
        )
        compressed(output / "expected/qualification.json.gz", qualification_path.read_bytes())
        compressed_json(output / "evidence/native-references.json.gz", native)
        (output / "README.md").write_text(
            "# Saved-score metric replay\n\nRequires Python 3.11+ and NumPy only. From any location run:\n\n```text\npython replay_transport.py --bundle . --output ../new-replay-receipt.json\n```\n\n"
            + replay.SCOPE
            + "\n\nThe retained auditor snapshots were authored independently for the native audits; this replay reuses them and is not another independent audit. All latent/prose/qualification metrics and 10,000-draw paired context intervals are reconstructed before saved result numbers are parsed. Integrity verification hashes compressed result bytes first. Raw prose text, recorded finish reason and generated-token counts are replayed; tokenizer/forced-prefix alignment remains native evidence. Neither activations nor coefficients/model weights are included. Native absolute paths in evidence are metadata strings, never input paths for replay. An unqualified comparator remains unqualified.\n",
            encoding="utf-8",
        )
        native_references = {
            str(path): file_sha256(path)
            for path in [
                campaign / "campaign_state.json",
                qualification_path,
                *[campaign / key / "features.npz" for key in ("llama", "qwen")],
            ]
        }
        native_references.update(bindings)
        manifest = finish_manifest(
            output,
            replay,
            code_sha256=code,
            qualification_sha256=file_sha256(qualification_path),
            fixture=fixture,
            native_references=native_references,
        )
        replay.replay(output, allow_test_fixture=allow_test_fixture)
        return manifest
    except BaseException as error:
        # A failed export is evidence. Never silently replace it or omit members.
        with (output / "EXPORT_FAILED.json").open("x", encoding="utf-8") as stream:
            json.dump(
                {"failed_at": utc_now(), "error_type": type(error).__name__, "error": str(error)},
                stream,
                indent=2,
            )
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "latent-audit", "prose-audit", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = export(args.campaign, args.latent_audit, args.prose_audit, args.output)
    print(
        json.dumps(
            {
                "status": "exported_and_replayed",
                "members": len(manifest["members"]),
                "output": str(args.output),
            },
            indent=2,
        )
    )
    return manifest


if __name__ == "__main__":
    main()
