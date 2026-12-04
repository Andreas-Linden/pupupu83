"""Linear-memory operations for high-cardinality uniform CTMC bridge heads."""
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

DENSE_LIMIT = 32


def coefficients(bridge, times):
    decay = torch.exp(-bridge.decay * times)
    diagonal = (1 + (bridge.S - 1) * decay) / bridge.S
    off = (1 - decay) / bridge.S
    return off[:, None], (diagonal - off)[:, None]


def rows(off, gap, states, size):
    support = torch.arange(size, device=states.device)
    return off + gap * (states[:, None] == support[None, :])


def large_head_loss(bridge, current, endpoint, logits, times, step_size, duration):
    terminal = times >= 1.0 - step_size - 1e-6
    interior = ~terminal
    losses = torch.empty_like(times, dtype=logits.dtype)
    if bool(interior.any()):
        t, x, y = times[interior], current[interior], endpoint[interior]
        step_rows = bridge.kernel_scalar(duration * step_size)[x]
        off, gap = coefficients(bridge, duration * (1 - t - step_size).clamp_min(0.0))
        after_column = rows(off, gap, y, bridge.S)
        before_rows = rows(*coefficients(bridge, duration * (1 - t).clamp_min(1e-8)), x, bridge.S).clamp_min(1e-12)
        denom = before_rows.gather(1, y[:, None])
        true = step_rows * after_column / denom
        true = true / true.sum(-1, keepdim=True).clamp_min(1e-12)
        weights = torch.softmax(logits, dim=-1)[interior] / before_rows
        # The symmetric uniform kernel is off*11' + gap*I.
        continuation = off * weights.sum(-1, keepdim=True) + gap * weights
        learned = step_rows * continuation
        learned = learned / learned.sum(-1, keepdim=True).clamp_min(1e-12)
        losses[interior] = (true * (true.clamp_min(1e-12).log() - learned.clamp_min(1e-12).log())).sum(-1)
    if bool(terminal.any()):
        losses[terminal] = F.cross_entropy(logits[terminal], endpoint[terminal], reduction="none")
    return losses.mean()


@contextmanager
def memory_ops(model, canonical):
    original_loss = canonical._categorical_subset_loss
    original_marginal = model.CategoricalBridges.sample_bridge_marginal

    def loss(bridges, current, endpoint, logits, local_times, *, step_size, duration):
        if not any(b.S > DENSE_LIMIT for b in bridges.bridges):
            return original_loss(bridges,current,endpoint,logits,local_times,step_size=step_size,duration=duration)
        terms = []
        for j, (b, z) in enumerate(zip(bridges.bridges, logits, strict=True)):
            if b.S > DENSE_LIMIT:
                term = large_head_loss(b,current[:,j],endpoint[:,j],z,local_times,step_size,duration)
            else:
                term = original_loss(SimpleNamespace(d_cat=1,bridges=[b]),current[:,j:j+1],endpoint[:,j:j+1],
                                     [z],local_times,step_size=step_size,duration=duration)
            terms.append(term)
        return torch.stack(terms).mean()

    @torch.no_grad()
    def marginal(bridges,start,endpoint,local_time,*,duration):
        if not any(b.S > DENSE_LIMIT for b in bridges.bridges):
            return original_marginal(bridges,start,endpoint,local_time,duration=duration)
        if bool(((local_time < 0) | (local_time > 1)).any()):
            raise ValueError("Bridge times outside [0,1]")
        result = torch.empty_like(start)
        for j, b in enumerate(bridges.bridges):
            if b.S <= DENSE_LIMIT:
                out = original_marginal(SimpleNamespace(d_cat=1,bridges=[b]),start[:,j:j+1],endpoint[:,j:j+1],
                                        local_time,duration=duration)
                result[:,j] = out[:,0]
            else:
                forward = rows(*coefficients(b,duration*local_time),start[:,j],b.S)
                backward = rows(*coefficients(b,duration*(1-local_time)),endpoint[:,j],b.S)
                prob = forward * backward
                prob /= prob.sum(-1,keepdim=True).clamp_min(1e-12)
                result[:,j] = torch.multinomial(prob,1).squeeze(-1)
        return result

    with patch.object(canonical,"_categorical_subset_loss",loss), patch.object(model.CategoricalBridges,"sample_bridge_marginal",marginal):
        yield
