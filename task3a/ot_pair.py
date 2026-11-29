"""Reorder multi-scale noise with the OT sampler used by SPL_OFM.

``OFMModel.sample_gp_noise`` pairs a batch with
``OTPlanSampler(method="exact").sample_plan``. This uses that sampler's exact
solver and index draw. The optional gradient term uses adjacent valid
pixels to compare horizontal and vertical power differences.
"""
import numpy as np
import ot as pot
import torch
from torchcfm.optimal_transport import OTPlanSampler

_sampler = OTPlanSampler(method="exact")


def noise_permutation(noise, target, mask, *, gradient_weight=0.0):
    if noise.shape != target.shape or mask.shape != target.shape:
        raise ValueError("noise, target, and mask shapes must match")
    if not np.isfinite(gradient_weight) or gradient_weight < 0:
        raise ValueError("gradient_weight must be finite and nonnegative")
    cost = _masked_square_cost(noise, target, mask)
    if gradient_weight > 0:
        cost = cost + gradient_weight * _masked_gradient_cost(noise, target, mask)
    a, b = pot.unif(noise.shape[0]), pot.unif(target.shape[0])
    pi = _sampler.ot_fn(a, b, cost.detach().cpu().numpy())
    if not np.all(np.isfinite(pi)) or np.abs(pi.sum()) < 1e-8:
        pi = np.eye(noise.shape[0]) / noise.shape[0]
    i, j = _sampler.sample_map(pi, noise.shape[0], replace=False)
    if len(set(np.asarray(j).tolist())) != noise.shape[0]:
        raise RuntimeError("OT plan did not give a one-to-one matching")
    perm = torch.empty(noise.shape[0], dtype=torch.long)
    perm[torch.as_tensor(np.asarray(j), dtype=torch.long)] = torch.as_tensor(
        np.asarray(i), dtype=torch.long
    )
    return perm


def reorder_noise(noise, target, mask, *, gradient_weight=0.0):
    """Pair a batch. Across ranks the plan is computed once on the gathered batch."""
    import torch.distributed as dist
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return noise[noise_permutation(noise, target, mask, gradient_weight=gradient_weight)]
    world = dist.get_world_size()
    rank = dist.get_rank()

    def gather(value):
        host = value.detach().to("cpu").contiguous()
        parts = [torch.empty_like(host) for _ in range(world)]
        dist.all_gather(parts, host)
        return torch.cat(parts, 0)

    z_all = gather(noise)
    y_all = gather(target)
    m_all = gather(mask)
    if rank == 0:
        perm = noise_permutation(z_all, y_all, m_all, gradient_weight=gradient_weight)
    else:
        perm = torch.empty(z_all.shape[0], dtype=torch.long)
    dist.broadcast(perm, src=0)
    n = noise.shape[0]
    paired = z_all[perm]
    return paired[rank * n:(rank + 1) * n].to(device=noise.device, dtype=noise.dtype)


def _masked_square_cost(noise, target, mask):
    z = noise.detach().flatten(1).float()
    y = target.detach().flatten(1).float()
    m = mask.detach().flatten(1).to(dtype=z.dtype)
    # sum_p m_j (z_i - y_j)^2
    return z.square() @ m.T + (m * y.square()).sum(1) - 2 * (z @ (m * y).T)


def _masked_gradient_cost(noise, target, mask):
    valid = mask.bool()
    pixel_count = valid.flatten(1).sum(1)
    edge_count = torch.zeros_like(pixel_count)
    cost = noise.new_zeros((len(noise), len(target)), dtype=torch.float32)

    for axis in (-2, -1):
        edges = valid.size(axis) - 1
        edge_mask = valid.narrow(axis, 0, edges) & valid.narrow(axis, 1, edges)
        edge_count += edge_mask.flatten(1).sum(1)
        cost += _masked_square_cost(
            torch.diff(noise, dim=axis), torch.diff(target, dim=axis), edge_mask
        )

    # Preserve the original per-target weight while comparing mean edge error.
    return cost.clamp_min_(0) * (pixel_count / edge_count.clamp_min(1))
