"""Float64 log-domain uniform Sinkhorn and maximum-plan-mass assignment."""
import math

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch


def sinkhorn_plan(cost, *, device="cpu", eta=.1, tolerance=1e-9, max_iterations=2000):
    device = torch.device(device)
    device = torch.device("cpu") if device.type == "mps" else device
    cost = torch.as_tensor(cost, dtype=torch.float64, device=device)
    if cost.ndim != 2 or len(cost) == 0 or cost.shape[0] != cost.shape[1]:
        raise ValueError("Sinkhorn expects a nonempty square cost matrix")
    if not torch.isfinite(cost).all():
        raise ValueError("Sinkhorn received a nonfinite cost")
    kernel = -(cost / cost.max().clamp_min(1e-12)) / eta
    mass = -math.log(len(cost))
    left = torch.zeros(len(cost), dtype=torch.float64, device=device)
    right = torch.zeros_like(left)
    for iteration in range(1, max_iterations + 1):
        previous = left
        left = mass - torch.logsumexp(kernel + right[None], dim=1)
        right = mass - torch.logsumexp(kernel + left[:, None], dim=0)
        if (left - previous).abs().max().item() <= tolerance:
            log_plan = left[:, None] + kernel + right[None]
            return torch.exp(log_plan - log_plan.max()).cpu().numpy(), iteration
    raise RuntimeError(f"Log-domain Sinkhorn did not converge in {max_iterations} iterations")


def max_plan_assignment(plan):
    rows, permutation = linear_sum_assignment(-plan)
    if not np.array_equal(rows, np.arange(len(plan))):
        raise RuntimeError("Invalid plan assignment")
    return permutation
