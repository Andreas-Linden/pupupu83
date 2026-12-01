"""Scoped learned last-step recoupling for the archived Kaggle seed-0 trainers."""

from contextlib import contextmanager
import math
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist
import torch


MODE = "exact_step_matched"
_PROJECTOR = "learned_final_step_kl__sinkhorn__hungarian_plan_mass"
_MAX_TEMP_BYTES = 16 * 1024**2


def pair_cost(mean, probabilities, target_x, target_c, variance):
    """Raw conditional KL. The archived planner applies its existing max scaling."""
    mean, target_x = np.asarray(mean), np.asarray(target_x)
    target_c = np.asarray(target_c)
    if (mean.ndim < 2 or mean.shape != target_x.shape or not len(mean)
            or target_c.shape != (*mean.shape[:-1], len(probabilities))
            or not np.issubdtype(target_c.dtype, np.integer)
            or not math.isfinite(variance) or variance <= 0):
        raise ValueError("Invalid terminal conditional geometry or variance")
    rows = len(mean)
    cost = cdist(mean.reshape(rows, -1), target_x.reshape(rows, -1), "sqeuclidean")
    cost /= 2 * variance
    chunk = max(1, _MAX_TEMP_BYTES // (rows * cost.itemsize))
    for head, values in enumerate(probabilities):
        values = np.asarray(values, dtype=np.float64)
        if values.shape[:-1] != mean.shape[:-1]:
            raise ValueError("Terminal categorical probabilities have incorrect row or step order")
        values = values.reshape(rows, -1, values.shape[-1])
        labels = target_c[..., head].reshape(rows, -1)
        if ((labels < 0).any() or (labels >= values.shape[-1]).any()
                or not np.isfinite(values).all() or (values < 0).any()):
            raise ValueError("Invalid categorical support or transition probability")
        totals = values.sum(axis=-1, keepdims=True)
        if not np.allclose(totals, 1, atol=2e-6, rtol=0):
            raise ValueError("Terminal categorical rows are not normalized")
        # torch.multinomial interprets the supplied probabilities as relative weights.
        values = values / totals
        for step in range(labels.shape[1]):
            for first in range(0, rows, chunk):
                last = min(first + chunk, rows)
                selected = values[first:last, step, labels[:, step]]
                if (selected <= 0).any():
                    raise FloatingPointError("A candidate label has zero terminal probability")
                cost[first:last] -= np.log(selected)
    if not np.isfinite(cost).all():
        raise FloatingPointError("Nonfinite terminal conditional KL")
    return cost


class TerminalWitness:
    """Observe the original sampler and let it consume every original RNG draw."""

    def __init__(self, bridge, steps, dt, sigma):
        self.bridge = bridge
        self.steps = steps
        self.step = 0
        self.dt = dt
        self.variance = sigma**2 * dt
        self.mean = None
        self.weights = []

    def advance(self, x, velocity):
        self.step += 1
        if self.step == self.steps:
            self.mean = (x + velocity * self.dt).detach().cpu().numpy()

    @contextmanager
    def capture(self):
        bridge_step = self.bridge.bridge_step
        multinomial = torch.multinomial

        def remember(weights, *args, **kwargs):
            self.weights.append(weights.detach().cpu().numpy().copy())
            return multinomial(weights, *args, **kwargs)

        def sample(*args, **kwargs):
            if self.step != self.steps:
                return bridge_step(*args, **kwargs)
            with patch.object(torch, "multinomial", remember):
                return bridge_step(*args, **kwargs)

        with patch.object(self.bridge, "bridge_step", sample):
            yield

    def result(self):
        if self.step != self.steps or self.mean is None or len(self.weights) != self.bridge.d_cat:
            raise RuntimeError("The archived sampler did not expose one complete terminal kernel")
        weights = tuple(w.reshape(*self.mean.shape[:-1], w.shape[-1]) for w in self.weights)
        return self.mean, weights, self.variance


@contextmanager
def news(canonical, recoupling):
    """Patch only canonical projection segments and the selected cost in this process."""
    original_project = canonical.project_blocks
    original_segment = canonical.sample_learned_segment
    original_match = recoupling.match_coupling
    witness = None

    def segment(net, bridges, start, cfg, time_start, time_end, direction, clock, device, **kwargs):
        nonlocal witness
        if witness is not None or cfg.n_snapshots != 2 or kwargs:
            raise RuntimeError("Expected one two-marginal News segment per recoupling call")
        steps = cfg.train_transitions_per_interval
        recorder = TerminalWitness(bridges, steps, (time_end - time_start) / steps, cfg.sigma)

        def hook(_net, inputs, output):
            recorder.advance(inputs[1], output[0])

        handle = net.register_forward_hook(hook)
        try:
            with recorder.capture():
                result = original_segment(net, bridges, start, cfg, time_start, time_end,
                                          direction, clock, device)
        finally:
            handle.remove()
        witness = (result[0], recorder.result())
        return result

    def cost(model_x, model_c, target_x, target_c, cfg, **kwargs):
        nonlocal witness
        if witness is None or witness[0].cont is not model_x or witness[0].cat is not model_c:
            raise RuntimeError("News recoupling did not consume the terminal kernel for this rollout")
        if cfg.recoupling_proposal_weight or cfg.assignment_mode != "nier":
            raise ValueError("Unexpected archived News projector policy")
        mean, weights, variance = witness[1]
        witness = None
        return pair_cost(mean, weights, target_x, target_c, variance)

    def match(*args, **kwargs):
        *arrays, diagnostics = original_match(*args, **kwargs)
        diagnostics.update(recoupling_cost_mode=MODE,
                           recoupling_cost_units="conditional_KL_nats_before_archived_max_scaling",
                           projector_algorithm=_PROJECTOR)
        return (*arrays, diagnostics)

    def project(*args, **kwargs):
        row = original_project(*args, **kwargs)
        return {**row, "native_config_dispatch_alias": row["recoupling_cost_mode"],
                "recoupling_cost_mode": MODE, "projector_algorithm": _PROJECTOR,
                "sinkhorn_backend": "torch_log_domain_fp64_on_cpu"}

    with (patch.object(canonical, "project_blocks", project),
          patch.object(canonical, "sample_learned_segment", segment),
          patch.object(recoupling, "normalized_endpoint_kl_cost", cost),
          patch.object(recoupling, "match_coupling", match)):
        yield
        if witness is not None:
            raise RuntimeError("An exact News terminal kernel was left unconsumed")


def window_axial(job, runtime):
    """Attach the cost to refreshes only, leaving fitting and readouts on their original paths."""
    if job.kind != "axial" or job.width != 61 or tuple(job.cards) != (2, 2, 2, 2, 7):
        raise ValueError("Expected the archived unconditional Rossmann W61 job with generated weekday")
    original_refresh = job.refresh
    original_forward = job.forward

    def refresh(direction, deadline):
        original_rollout = job.rollout
        chunks = []
        bank = None

        def rollout(*args, **kwargs):
            bridge, sigma = job.directional(direction)
            recorder = TerminalWitness(bridge, runtime.K, job.dt / runtime.K, sigma)

            def observe(model, x, c, u, day, weekday, past):
                drift, logits = original_forward(model, x, c, u, day, weekday, past)
                recorder.advance(x, drift.float())
                return drift, logits

            with recorder.capture(), patch.object(job, "forward", observe):
                result = original_rollout(*args, **kwargs)
            chunks.append(recorder.result())
            return result

        def assign(pred_x, pred_c, x, c, block):
            nonlocal bank
            if bank is None:
                if not chunks or len({piece[2] for piece in chunks}) != 1:
                    raise RuntimeError("Missing or inconsistent Rossmann terminal kernels")
                mean = np.concatenate([piece[0] for piece in chunks])
                weights = tuple(np.concatenate(parts) for parts in zip(
                    *(piece[1] for piece in chunks), strict=True))
                if mean.shape != tuple(pred_x.shape):
                    raise RuntimeError("Rossmann terminal row or window count changed")
                bank = mean, weights, chunks[0][2]
                chunks.clear()
            mean, weights, variance = bank
            rows = block.cpu().numpy()
            cost = pair_cost(mean[rows], tuple(w[rows] for w in weights),
                             x[block].detach().cpu().numpy(), c[block].detach().cpu().numpy(), variance)
            plan, receipt = runtime.ref._sinkhorn_plan(
                cost, job.cfg, torch.device("cpu"), normalize_by_max=True)
            if not receipt["sinkhorn_converged"]:
                raise RuntimeError("Archived Rossmann Sinkhorn failed for the exact-step cost")
            _, permutation = runtime.linear_sum_assignment(-plan)
            return block[torch.as_tensor(permutation, device=job.device)], receipt["sinkhorn_iterations_used"]

        with patch.object(job, "rollout", rollout), patch.object(job, "assign", assign):
            result = original_refresh(direction, deadline)
            if bank is None or chunks:
                raise RuntimeError("Rossmann refresh failed to consume its terminal kernel")
        return {**result, "recoupling_cost_mode": MODE}

    job.refresh = refresh
