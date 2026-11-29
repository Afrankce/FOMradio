"""Freeze FP32 Matérn draws so all compared AP/B models use the same fields."""

import argparse
from pathlib import Path

import numpy as np

from evaluate import read_test_manifest
from vendor.model.matern_source import SourceSampler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new path for the fixed fields")
    records = read_test_manifest(args.manifest)
    sampler = SourceSampler("MS", resolution=256, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_suffix(".staged.npy")
    fields = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(len(records), 1, 256, 256))
    for left in range(0, len(records), 4):
        metadata = [{"scene_id": f"{record['query']['scene']}|task3a-prior-{index}",
                     "steering_deg": record["query"]["angle"]}
                    for index, record in enumerate(records[left:left + 4], left)]
        sampled = sampler.sample(metadata, device=args.device, namespace="task3a-prior")
        fields[left:left + len(metadata)] = sampled.cpu().numpy()
    fields.flush()
    del fields
    partial.replace(args.out)


if __name__ == "__main__":
    main()
