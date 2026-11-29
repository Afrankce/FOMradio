"""Create the official Task 3(a) manifests and optional archived-protocol masks."""

import argparse
from pathlib import Path

from checkpoint import checkpoint_sha256
from radiolsr_regions import prepare_masks
from task3a import write_task3a_manifests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--masks", type=Path, help="Optional reusable LoS/NLoS mask archive")
    args = parser.parse_args()
    manifests = write_task3a_manifests(args.dataset, args.out)
    for split, path in manifests.items():
        print(split, checkpoint_sha256(path), path, flush=True)
    if args.masks:
        args.masks.parent.mkdir(parents=True, exist_ok=True)
        prepare_masks(args.dataset, manifests["test"], args.masks)


if __name__ == "__main__":
    main()
