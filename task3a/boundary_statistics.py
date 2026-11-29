"""Measure localization of power structures on the complete Task 3(a) Test."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


from power_structures import ridge_by_normal


NATIVE = 128
THRESHOLD_DB = 6
SHADOW_DB = 10
NEAR_M = 20
FAR_M = 50
NEIGHBORS = ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :]))


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def occupancy_masks(dataset):
    receivers = np.indices((NATIVE, NATIVE)).reshape(2, -1).T * 10 + 5

    @lru_cache(maxsize=800)
    def from_height(path):
        h = np.load(dataset / path, allow_pickle=False)
        if h.shape != (256, 256) or not np.isfinite(h).all() or (h < 0).any():
            raise ValueError(f"Unexpected native height grid: {path}")
        occupied = np.argwhere(h > 0) * 5 + 2.5
        distance = cKDTree(occupied).query(receivers)[0].reshape(NATIVE, NATIVE)
        containing = (h.reshape(NATIVE, 2, NATIVE, 2) > 0).any(axis=(1, 3))
        return distance <= NEAR_M, distance > FAR_M, containing

    return from_height


def update_pixels(counters, masks, valid, band, band_support, beam_overlap, residual_overlap, shadow, excess):
    for name, group in masks.items():
        c = counters[name]
        c["valid"] += int(np.count_nonzero(valid & group))
        c["beam_minus_truth_db_sum"] -= float(excess[valid & group].sum(dtype=np.float64))
        c["strong_shadow"] += int(np.count_nonzero(shadow & group))
        c["bright_eligible"] += int(np.count_nonzero(band_support & group))
        c["bright"] += int(np.count_nonzero(band & group))
        c["bright_at_same_beam_ridge"] += int(np.count_nonzero(beam_overlap & group))
        c["bright_retained_in_residual"] += int(np.count_nonzero(residual_overlap & group))


def update_edges(edges, overlap, valid, y, beam, excess, los, near, far, occupied, shadow):
    for left, right in NEIGHBORS:
        support = valid[left] & valid[right]
        dy = y[right] - y[left]
        db = beam[right] - beam[left]
        is_truth = support & (np.abs(dy) >= THRESHOLD_DB)
        is_residual = support & (np.abs(excess[right] - excess[left]) >= THRESHOLD_DB)
        is_beam = support & (np.abs(db) >= THRESHOLD_DB)
        crossing = support & (los[left] != los[right])
        shadow_edge = support & (shadow[left] != shadow[right])
        # Near-building is a broad proximity cue. Both endpoints are required
        # for the strictly far group and either endpoint suffices for near.
        is_near = support & (near[left] | near[right])
        is_far = support & far[left] & far[right]
        building_edge = support & (occupied[left] != occupied[right])
        groups = {
            "all": support,
            "inside_los": support & los[left] & los[right],
            "inside_nlos": support & ~los[left] & ~los[right],
            "los_transition": crossing,
            "near_building": is_near,
            "far_building": is_far,
        }
        for name, group in groups.items():
            edges[name].update(
                scored=int(group.sum()), sharp=int((group & is_truth).sum()),
                residual_sharp=int((group & is_residual).sum()), beam_sharp=int((group & is_beam).sum()),
                shadow_front=int((group & shadow_edge).sum()),
            )
        for name, cue in (("los_transition", crossing), ("near_building", is_near),
                          ("building_footprint_transition", building_edge), ("beam_sharp", is_beam)):
            overlap[name].update(scored=int(cue.sum()),
                                 truth_sharp=int((cue & is_truth).sum()),
                                 shadow_front=int((cue & shadow_edge).sum()))
        overlap["beam_sharp"]["same_sign_truth_sharp"] += int(
            (is_beam & is_truth & (np.signbit(db) == np.signbit(dy))).sum()
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from evaluate import load_visibility, read_test_manifest

    records = read_test_manifest(args.manifest)
    visibility = load_visibility(args.masks, args.manifest, records)
    building_masks = occupancy_masks(args.dataset)

    @lru_cache(maxsize=21)
    def read_beam(path):
        return np.load(args.dataset / path, allow_pickle=False).astype(np.float32, copy=False)

    pixels, edges, overlap = (defaultdict(Counter) for _ in range(3))
    for index, row in enumerate(records):
        q = row["query"]
        y = np.load(args.dataset / row["supervision"]["target"], allow_pickle=False)
        y = y.astype(np.float32, copy=False)
        beam = read_beam(q["beam"])
        los = visibility[q["scene"]]
        near, far, occupied = building_masks(q["height"])
        valid = (y > -300) & (y < 0) & np.isfinite(beam) & (beam > -300)
        excess = np.where(valid, y - beam, 0)
        shadow = valid & (excess <= -SHADOW_DB)
        y_high = y >= np.quantile(y[valid], .75)
        b_high = beam >= np.quantile(beam[valid], .75)
        truth_ridges, band_support = ridge_by_normal(y, valid, y_high, THRESHOLD_DB)
        beam_ridges, _ = ridge_by_normal(beam, valid, b_high, THRESHOLD_DB)
        excess_ridges, _ = ridge_by_normal(excess, valid, y_high, THRESHOLD_DB)
        band = truth_ridges.any(axis=0)
        groups = dict(all=valid, los=los, nlos=~los, near_building=near, far_building=far,
                      near_los=near & los, far_los=far & los, near_nlos=near & ~los, far_nlos=far & ~los)
        update_pixels(pixels, groups, valid, band, band_support,
                      (truth_ridges & beam_ridges).any(axis=0),
                      (truth_ridges & excess_ridges).any(axis=0), shadow, excess)
        update_edges(edges, overlap, valid, y, beam, excess, los, near, far, occupied, shadow)
        if (index + 1) % 4200 == 0:
            print(f"Verified boundary statistics for {index + 1}/16800", flush=True)

    result = dict(
        maps=len(records), scenes=len(visibility), manifest_sha256=sha256(args.manifest),
        mask_sha256=sha256(args.masks),
        shadow_attenuation_db=SHADOW_DB, sharp_db=THRESHOLD_DB, near_m=NEAR_M, far_m=FAR_M,
        pixels=pixels, edges=edges, localization=overlap,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    staged = args.out.with_suffix(".json.tmp")
    staged.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staged.replace(args.out)


if __name__ == "__main__":
    main()
