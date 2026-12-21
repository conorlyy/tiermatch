"""Rebuild all expected records from the pinned source and compare every output."""

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.prepare_trec2023_dataset import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/trec_2023"))
    args = parser.parse_args()
    print(json.dumps(validate(args.raw_dir, args.dataset_dir), indent=2))


if __name__ == "__main__":
    main()
