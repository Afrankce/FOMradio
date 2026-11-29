"""Apply the RadioLSR mean-blockage rule to native U6G receivers."""

from functools import lru_cache
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np


SAMPLES = 512
EPSILON = 1e-6
TX_HEIGHT_M = 40.0
RX_HEIGHT_M = 1.5
HEIGHT_SPACING_M = 5.0
RX_SPACING_M = 10.0
NATIVE_SIZE = 128
HEIGHT_SIZE = 256
SCENE_START_M = -640.0


@lru_cache(maxsize=1)
def ray_samples():
    fractions = np.arange(1, SAMPLES + 1, dtype=np.float64) / (SAMPLES + 1)
    receivers = SCENE_START_M + RX_SPACING_M * (np.arange(NATIVE_SIZE) + 0.5)
    xy = np.floor((receivers[:, None] * fractions - SCENE_START_M) / HEIGHT_SPACING_M).astype(np.uint16)
    cells = xy[:, None, :] * np.uint16(HEIGHT_SIZE) + xy[None, :, :]
    heights = TX_HEIGHT_M + fractions * (RX_HEIGHT_M - TX_HEIGHT_M)
    return cells, heights


def mean_blockage(height_m):
    height_m = np.asarray(height_m)
    if height_m.shape != (HEIGHT_SIZE, HEIGHT_SIZE) or not np.isfinite(height_m).all() or np.any(height_m < 0):
        raise ValueError("expected a finite, nonnegative 256x256 U6G height raster in metres")
    cells, heights = ray_samples()
    depth = height_m.ravel()[cells].astype(np.float64, copy=False)
    np.subtract(depth, heights, out=depth)
    np.maximum(depth, 0.0, out=depth)
    return depth.mean(axis=-1)


def protocol():
    return dict(
        reference="arXiv:2609.11255v1, Eqs. (17)-(18)",
        rule="mean(max(roof height - ray height, 0)) <= epsilon is LoS",
        epsilon=EPSILON,
        samples=SAMPLES,
        interpolation="uniform interior points m/(M+1), m=1,...,M",
        tx_xyz_m=[0.0, 0.0, TX_HEIGHT_M],
        rx_height_m=RX_HEIGHT_M,
        height_spacing_m=HEIGHT_SPACING_M,
        rx_spacing_m=RX_SPACING_M,
        native_grid=NATIVE_SIZE,
        input_heights="raw metres, use the containing 5 m cell",
    )


def native_power(field_db):
    """Sample the 256-grid dB field at the native receiver centres."""
    return np.asarray(field_db, dtype=np.float64).reshape(NATIVE_SIZE, 2, NATIVE_SIZE, 2).mean((1, 3))


def native_support(native_target, observed_256=None):
    valid = (native_target > -300.0) & (native_target < 0.0)
    if observed_256 is not None:
        observed = observed_256.reshape(NATIVE_SIZE, 2, NATIVE_SIZE, 2).any((1, 3))
        valid &= ~observed
    return valid


def score_region(error_db, mask):
    error = error_db[mask]
    if not error.size:
        return None, None
    if not np.isfinite(error).all():
        raise ValueError("non-finite error at a scored pixel")
    return float(np.abs(error).mean()), float(np.square(error).mean() ** 0.5)


def prepare_masks(dataset, manifest, output):
    payload = manifest.read_bytes()
    records = json.loads(payload)
    heights = {}
    for item in records:
        query = item["query"]
        scene, height = query["scene"], query["height"]
        if heights.setdefault(scene, height) != height:
            raise ValueError(f"inconsistent height path for {scene}")
    if len(records) != 16800 or len(heights) != 800:
        raise ValueError("expected full official Task 3(a) Test")

    scenes = sorted(heights, key=lambda scene: int(scene[1:]))
    masks = np.empty((len(scenes), NATIVE_SIZE, NATIVE_SIZE), dtype=bool)
    for i, scene in enumerate(scenes):
        height = np.load(dataset / heights[scene], allow_pickle=False)
        masks[i] = mean_blockage(height) <= EPSILON
        if (i + 1) % 100 == 0:
            print(f"Built {i + 1}/{len(scenes)} scene masks", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream, scenes=np.asarray(scenes), los=masks,
            protocol=json.dumps(protocol()),
            manifest_sha256=hashlib.sha256(payload).hexdigest(),
        )
    temporary.replace(output)
    print(f"Saved {len(scenes)} masks to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    arguments = parser.parse_args()
    prepare_masks(arguments.dataset, arguments.manifest, arguments.out)
