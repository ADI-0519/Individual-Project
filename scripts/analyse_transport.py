"""Score a completed fresh transport capture with unchanged fitted heads."""

import argparse
from pathlib import Path

from latent_probes.transport_analysis import analyse_capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--frozen-fit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = analyse_capture(args.capture, args.frozen_fit, args.output)
    print(result["comparisons"]["C_Mixed_minus_A512"])


if __name__ == "__main__":
    main()
