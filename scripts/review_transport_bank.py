"""Export score-blind prose packets or check independent agent annotations."""

import argparse
from pathlib import Path

from latent_probes.storage import atomic_json, file_sha256, read_json, utc_now


def require(condition, message):
    if not condition:
        raise ValueError(message)


def export(compiled):
    compiled = Path(compiled)
    packet, key = (read_json(compiled / name) for name in ("review_packet.json", "review_key.json"))
    for author in ("agent_a", "agent_b"):
        output = compiled / (author + "_blind_packet.json")
        require(not output.exists(), "Preserve prior review packets")
        records = [r for r in packet["records"] if key[r["id"]]["author_pool"] == author]
        require(len(records) == 108, "Need 108 blind prompts per drafting pool")
        atomic_json(
            output,
            {
                "schema": "transport-blind-review-subpacket-v1",
                "records": records,
                "instructions": "Read prose only. Answer final question and correction factors; do not open the formal key or model outcomes.",
            },
        )


def check(compiled, answers, output):
    compiled, output = Path(compiled), Path(output)
    require(not output.exists(), "Preserve previous semantic review receipts")
    key = read_json(compiled / "review_key.json")
    require(len(answers) == 2, "Two independently completed agent annotations are required")
    seen, reviewers = set(), set()
    bindings = {
        (compiled / name).as_posix(): file_sha256(compiled / name)
        for name in (
            "bank.json",
            "review_packet.json",
            "review_key.json",
            "agent_a_blind_packet.json",
            "agent_b_blind_packet.json",
        )
    }
    for path in answers:
        data = read_json(path)
        require(
            data.get("schema") == "transport-blind-agent-answers-v1"
            and data.get("reviewer_type") == "agent"
            and data.get("human_review_complete") is False,
            "Annotations must explicitly identify agent review",
        )
        require(
            data.get("formal_key_opened") is False and data.get("model_outcomes_opened") is False,
            "Review is not score/key blind",
        )
        reviewer = data.get("reviewer_id")
        require(
            isinstance(reviewer, str) and reviewer and reviewer not in reviewers,
            "Need two named reviewers",
        )
        reviewers.add(reviewer)
        packet = Path(data["packet_path"])
        require(packet.resolve().parent == compiled.resolve(), "Wrong review packet")
        require(
            isinstance(data.get("packet_sha256"), str)
            and data["packet_sha256"].lower() == file_sha256(packet),
            "Review packet changed",
        )
        expected = {r["id"] for r in read_json(packet)["records"]}
        records = data["records"]
        require(
            len(records) == len(expected) and {r["id"] for r in records} == expected,
            "Review coverage incomplete",
        )
        require(seen.isdisjoint(expected), "Duplicate review assignment")
        seen.update(expected)
        for record in records:
            truth = key[record["id"]]
            require(
                record.get("acceptable") is True and record.get("issues") == [],
                "Unresolved semantic issue",
            )
            require(record.get("verdict") == truth["gold"], "Semantic final answer disagrees")
            require(record.get("factors") == truth["factors"], "Semantic factors disagree")
        bindings[Path(path).as_posix()] = file_sha256(path)
    require(
        seen == set(key) and len(seen) == 216, "All contexts/renderers/controls must be reviewed"
    )
    receipt = {
        "schema": "transport-semantic-review-v1",
        "status": "pass",
        "created_at": utc_now(),
        "bank_sha256": file_sha256(compiled / "bank.json"),
        "records": len(seen),
        "reviewers": sorted(reviewers),
        "human_review_complete": False,
        "reviewer_type": "agent",
        "model_calls": 0,
        "scope": "Independent score-blind agent prose annotation, not independent human validation",
        "input_sha256": bindings,
    }
    atomic_json(output, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("export", "check"))
    parser.add_argument("--compiled", required=True, type=Path)
    parser.add_argument("--answers", nargs=2, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.stage == "export":
        export(args.compiled)
    else:
        require(
            args.answers is not None and args.output is not None,
            "Need completed answers and a receipt path",
        )
        print(check(args.compiled, args.answers, args.output))


if __name__ == "__main__":
    main()
