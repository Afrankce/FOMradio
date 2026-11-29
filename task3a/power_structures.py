"""Native-grid power ridges, shadow masks and model structure scores."""

from collections import Counter

import numpy as np

from radiolsr_regions import native_support

NORMALS = ((0, 1), (1, 0), (1, 1), (1, -1))


def offset(field, dy, dx):
    padded = np.pad(field, 2)
    h, w = field.shape
    return padded[2+dy:2+dy+h, 2+dx:2+dx+w]


def three_along(field, dy, dx):
    centre = field & offset(field, dy, dx) & offset(field, -dy, -dx)
    return centre | offset(centre, dy, dx) | offset(centre, -dy, -dx)


def ridge_by_normal(field, valid, high_power, prominence):
    support, ridges = [], []
    for dy, dx in NORMALS:
        tangent = (-dx, dy)
        local_support = valid & offset(valid, dy, dx) & offset(valid, -dy, -dx)
        candidate = np.zeros_like(valid)
        for radius in (1, 2):
            ry, rx = radius * dy, radius * dx
            valid_flanks = local_support & offset(valid, ry, rx) & offset(valid, -ry, -rx)
            flanks = np.maximum(offset(field, ry, rx), offset(field, -ry, -rx))
            candidate |= valid_flanks & high_power & (field - flanks >= prominence)
        support.append(three_along(local_support, *tangent))
        ridges.append(three_along(candidate, *tangent))
    return np.stack(ridges), np.any(support, axis=0)


def edge_counts(metrics, prediction, truth, valid, los):
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        support = valid[a] & valid[b]
        gt = truth[b] - truth[a]
        pred = prediction[b] - prediction[a]
        sharp = support & (np.abs(gt) >= 6)
        sharp_nlos = sharp & ~los[a] & ~los[b]
        metrics['tv_truth'] += float(np.abs(gt[support]).sum(dtype=np.float64))
        metrics['tv_prediction'] += float(np.abs(pred[support]).sum())
        metrics['nlos_sharp_truth'] += float(np.abs(gt[sharp_nlos]).sum(dtype=np.float64))
        metrics['nlos_sharp_prediction'] += float(np.abs(pred[sharp_nlos]).sum())
        metrics['sharp'] += int(sharp.sum())
        metrics['sharp_detected'] += int((sharp & (pred * np.sign(gt) >= 6)).sum())


def structure_counts(prediction, truth, beam, los):
    valid = native_support(truth)
    power_valid = valid & np.isfinite(beam) & (beam > -300)
    shadow = power_valid & ((beam - truth) >= 10)
    bright = np.zeros_like(valid)
    if power_valid.any():
        high = truth >= np.quantile(truth[power_valid], 0.75)
        ridge, _ = ridge_by_normal(truth, power_valid, high, 6)
        bright = ridge.any(axis=0)

    counts = Counter()
    edge_counts(counts, prediction, truth, valid, los)
    for label, mask in (("strong_shadow", shadow), ("bright_band", bright)):
        residual = prediction[mask] - truth[mask]
        counts[f"{label}_pixels"] = int(mask.sum())
        counts[f"{label}_signed_error_db"] = float(residual.sum())
        counts[f"{label}_absolute_error_db"] = float(np.abs(residual).sum())
    return dict(counts)


def aggregate_structure(rows):
    totals = Counter()
    for row in rows:
        totals.update(row)
    result = dict(totals)
    for name, numerator, denominator in (
        ("sharp_recall", "sharp_detected", "sharp"),
        ("tv_ratio", "tv_prediction", "tv_truth"),
        ("nlos_sharp_amplitude_ratio", "nlos_sharp_prediction", "nlos_sharp_truth"),
    ):
        result[name] = totals[numerator] / totals[denominator] if totals[denominator] else None
    for label in ("bright_band", "strong_shadow"):
        count = totals[f"{label}_pixels"]
        result[f"{label}_mae_db"] = totals[f"{label}_absolute_error_db"] / count if count else None
        result[f"{label}_bias_db"] = totals[f"{label}_signed_error_db"] / count if count else None
    return result
