"""Replay the prespecified exact-ID observed-report secondary without models."""

import argparse
import json
from pathlib import Path

from latent_probes.contextual_probe_natural import analyse_natural
from latent_probes.provided_fact_contract import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--verify", type=Path, required=True)
    args = parser.parse_args()
    report = analyse_natural(args.run)
    if digest(report) != digest(json.loads(args.verify.read_bytes())):
        raise ValueError("Exact-ID natural secondary differs from saved report")
    print(
        json.dumps(
            {
                "status": "passed",
                "reports": report["scheduled_original_reports"],
                "matched": report["matched_reports"],
                "model_calls": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
