"""Learned terminal conditional cost for the archived window and Day-0 recouplers."""

import numpy as np
from scipy.spatial.distance import cdist
import torch

from .temporal_law import smooth_probabilities
from .sinkhorn import max_plan_assignment, sinkhorn_plan


class TerminalAssignment:
    """Consume each sampler batch once and solve completed original fiber blocks."""

    def __init__(self, candidates, blocks, variance, *, smooth=False, audit=None):
        self.audit = audit
        self.smooth = smooth
        if not np.isfinite(variance) or variance <= 0:
            raise ValueError("Exact terminal KL requires positive finite variance")
        self.candidates = candidates
        self.x, self.c = (value.detach().cpu().numpy() for value in candidates)
        self.variance = variance
        self.blocks = blocks
        self.owner = np.full(len(self.x), -1, dtype=int)
        self.slot = np.empty(len(self.x), dtype=int)
        self.permutation = np.arange(len(self.x))
        self.pending = {}
        self.solved = set()
        self.iterations = 0
        self.expected = set()
        for block, (_, indices) in enumerate(blocks):
            if len(indices) > 1:
                self.expected.add(block)
                self.owner[indices] = block
                self.slot[indices] = np.arange(len(indices))

    def observe(self, ids, mean, mask, weights):
        ids = ids.detach().cpu().numpy()
        mask = mask.detach().cpu().numpy()
        values = mean.detach().cpu().numpy()
        if mask.ndim == 1:  # Archived Day-0 initializer has one active step.
            mask, values = mask[:, None], values[:, None]
        if len(weights) != self.c.shape[-1]:
            raise ValueError("Terminal categorical head inventory differs")
        block_ids = self.owner[ids]
        if (block_ids < 0).all():
            return
        heads = []
        raw_zeros = []
        for probability in weights:
            active = probability.detach().cpu().numpy().astype(np.float64)
            if len(active) != mask.sum() or (active < 0).any() or not np.isfinite(active).all():
                raise ValueError("Invalid archived terminal probabilities")
            totals = active.sum(-1, keepdims=True)
            if not np.allclose(totals, 1, atol=2e-6, rtol=0):
                raise ValueError("Terminal probabilities are not normalized")
            dense = np.zeros((*mask.shape, active.shape[-1]), dtype=np.float64)
            # The archived sampler uses a finite-precision inverse CDF and
            # assigns its entire remaining tail to the last state.
            cuts = probability.cumsum(-1)[..., :-1].clamp(0, 1).cpu().numpy().astype(np.float64)
            edges = np.pad(cuts, ((0, 0), (1, 0)))
            actual = np.diff(np.column_stack((edges, np.ones(len(edges)))), axis=-1)
            dense[mask] = smooth_probabilities(actual) if self.smooth else actual
            heads.append(dense)
            if self.audit is not None:
                zeros = np.zeros(dense.shape, dtype=bool)
                zeros[mask] = actual == 0
                raw_zeros.append(zeros)
        for key in sorted(set(block_ids) - {-1}):
            length, indices = self.blocks[key]
            local = np.flatnonzero(block_ids == key)
            if key in self.solved or not mask[local, :length].all() or mask[local, length:].any():
                raise ValueError("Invalid terminal block row, order, or active prefix")
            rows = self.slot[ids[local]]
            target = self.x[indices, :length]
            width = length * target.shape[-1]
            cost = cdist(values[local, :length].reshape(len(local), width),
                         target.reshape(len(indices), width), "sqeuclidean")
            cost /= 2 * self.variance
            for head, probability in enumerate(heads):
                labels = self.c[indices, :length, head]
                if (labels < 0).any() or (labels >= probability.shape[-1]).any():
                    raise ValueError("Candidate label outside the terminal head support")
                for step in range(length):
                    p = probability[local, step][:, labels[:, step]]
                    if self.audit is not None:
                        frequency = np.bincount(labels[:, step], minlength=probability.shape[-1])
                        zeros = raw_zeros[head][local, step].sum(0) @ frequency
                        self.audit.selection(key, zeros, p.size, float(p.min()))
                    if (p <= 0).any():
                        raise FloatingPointError("A candidate has zero terminal probability")
                    cost -= np.log(p)
            if key not in self.pending:
                self.pending[key] = (np.empty((len(indices), len(indices))), np.zeros(len(indices), dtype=bool))
            matrix, seen = self.pending[key]
            if seen[rows].any() or not np.isfinite(cost).all():
                raise ValueError("Invalid or repeated terminal cost row")
            matrix[rows] = cost
            seen[rows] = True
            if seen.all():
                plan, iterations = sinkhorn_plan(matrix, device="cpu")
                permutation = max_plan_assignment(plan)
                self.permutation[indices] = indices[permutation]
                if self.audit is not None:
                    self.audit.plan(key, matrix, plan, permutation, iterations)
                self.iterations = max(self.iterations, iterations)
                self.solved.add(key)
                del self.pending[key]

    def finish(self):
        if self.pending or self.solved != self.expected:
            raise ValueError("Missing complete terminal kernel blocks")
        index = torch.as_tensor(self.permutation, device=self.candidates[0].device)
        return tuple(value[index] for value in self.candidates), self.iterations
