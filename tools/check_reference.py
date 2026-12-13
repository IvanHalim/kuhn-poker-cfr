"""Check a reproduced 50,000-round export and its six exact measurement rows."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    reference_model = (ROOT / "poker_lab/data/kuhn_cfr.json").read_bytes()
    reference_rows = json.loads((ROOT / "benchmarks/reference_training.json").read_text())["history"]
    if args.model.read_bytes() != reference_model:
        raise AssertionError("Policy export differs from the saved reference bytes.")
    actual_rows = json.loads(args.report.read_text())["history"]
    if len(actual_rows) != len(reference_rows):
        raise AssertionError("History length differs. Use --report-every 10000.")
    for original, current in zip(reference_rows, actual_rows):
        if any(current[k] != v for k, v in original.items()):
            raise AssertionError(f"Reference metrics differ at iteration {original['iterations']}.")
    print(f"Identical policy SHA-256 {hashlib.sha256(reference_model).hexdigest()}")
    print(f"All {len(reference_rows)} reference rows match exactly.")


if __name__ == "__main__":
    main()
