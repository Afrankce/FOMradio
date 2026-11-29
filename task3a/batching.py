"""Global-batch index draws for the Task 3(a) manifests.

Every record in the list is eligible. The draw is not restricted to the
angles -14, 0 and +14.
"""
import hashlib

import numpy as np


def _seed(*values):
    digest = hashlib.sha256("|".join(map(str, values)).encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


def indices_for(records, seed, step, size=128):
    """Sample ``size`` distinct records from the whole manifest."""
    if len(records) < size:
        raise ValueError("manifest is shorter than the global batch")
    rng = np.random.default_rng(_seed(seed, "batch", step))
    return rng.choice(len(records), size=size, replace=False).tolist()


def ot_validation_slices(n_records, world, global_batch):
    """Cover a manifest with batches that can be gathered across ranks.

    Each gathered slice has a length divisible by ``world``. A trailing piece
    shorter than ``world`` is returned with ``gathered=False`` so one rank can
    score it without an all-gather.
    """
    if world < 1 or global_batch % world:
        raise ValueError("global batch must be divisible by the world size")
    offset = 0
    slices = []
    while offset < n_records:
        remain = n_records - offset
        if remain < world:
            slices.append((offset, n_records, False))
            break
        span = min(global_batch, remain)
        span -= span % world
        slices.append((offset, offset + span, True))
        offset += span
    return slices
