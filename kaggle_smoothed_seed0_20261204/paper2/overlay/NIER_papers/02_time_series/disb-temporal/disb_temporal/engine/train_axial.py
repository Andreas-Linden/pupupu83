"""Bidirectional whole-window fitting and audited Eq. (4) recoupling."""
import torch

from ..core.bridges import product
from ..core.recoupling import assign_window_bank, conditioning_blocks
from .sampler import euler


def initialize(trainer, day0=False):
    if day0:
        x, c = trainer.x[:, :1], trainer.c[:, :1]
        mask, fibers = trainer.mask[:, :1], trainer.fibers[:, :1]
    else:
        x, c = trainer.x, trainer.c
        mask, fibers = trainer.mask, trainer.fibers
    blocks = conditioning_blocks(mask.cpu().numpy(), fibers.cpu().numpy(), trainer.config["block"])
    source = product(x, c, trainer.cards, trainer.random_x, trainer.random_c)
    return (source, (x, c)), blocks


@torch.no_grad()
def refresh_historical(trainer, direction, blocks, *, day0=False):
    x = trainer.x[:, :1] if day0 else trainer.x
    c = trainer.c[:, :1] if day0 else trainer.c
    target = (x, c)
    prior = product(x, c, trainer.cards, trainer.random_x, trainer.random_c)
    forward = direction.endswith("forward")
    source, candidates = (prior, target) if forward else (target, prior)
    chunks = []
    for ids in torch.arange(len(x), device=x.device).split(trainer.batch):
        trainer.check_deadline()
        left, cats = (values[ids] for values in source)
        if day0:
            left, cats = left[:, 0], cats[:, 0]
            mask, day, weekday = trainer.mask[ids, 0], trainer.day[ids, 0], trainer.weekday[ids, 0]
        else:
            mask, day, weekday = trainer.mask[ids], trainer.day[ids], trainer.weekday[ids]
        values = euler(trainer.nets[direction], left, cats.clone(), day, weekday, mask,
                       sigma=trainer.day0_sigma if day0 else trainer.sigma, alpha=1., cards=trainer.cards,
                       readout="noise_on", continuous=trainer.random_x, categorical=trainer.random_c)
        chunks.append(tuple(a[:, None] for a in values) if day0 else values)
    prediction = tuple(torch.cat(parts) for parts in zip(*chunks))
    # Frozen Eq. (4) implementation uses the CPU for its exact assignment blocks.
    aligned, iterations = assign_window_bank(prediction, candidates, blocks)
    return ((source, aligned) if forward else (aligned, source)), iterations


from ..core.temporal_law import MODE
from ..core.terminal_cost import TerminalAssignment
from .sampler import K

@torch.no_grad()
def refresh_exact(trainer, direction, blocks, *, day0=False, smooth=False, audit=None):
    x = trainer.x[:, :1] if day0 else trainer.x
    c = trainer.c[:, :1] if day0 else trainer.c
    target = (x, c)
    prior = product(x, c, trainer.cards, trainer.random_x, trainer.random_c)
    forward = direction.endswith("forward")
    source, candidates = (prior, target) if forward else (target, prior)
    sigma = trainer.day0_sigma if day0 else trainer.sigma
    assignment = TerminalAssignment(candidates, blocks, sigma**2 / K, smooth=smooth, audit=audit)
    for ids in torch.arange(len(x), device=x.device).split(trainer.batch):
        trainer.check_deadline()
        left, cats = (values[ids] for values in source)
        if day0:
            left, cats = left[:, 0], cats[:, 0]
            mask, day, weekday = trainer.mask[ids, 0], trainer.day[ids, 0], trainer.weekday[ids, 0]
        else:
            mask, day, weekday = trainer.mask[ids], trainer.day[ids], trainer.weekday[ids]
        euler(trainer.nets[direction], left, cats.clone(), day, weekday, mask,
              sigma=sigma, alpha=1., cards=trainer.cards, readout="noise_on",
              continuous=trainer.random_x, categorical=trainer.random_c,
              observe_terminal=lambda mean, valid, weights: assignment.observe(ids, mean, valid, weights))
    aligned, iterations = assignment.finish()
    return ((source, aligned) if forward else (aligned, source)), iterations

def refresh(trainer, direction, blocks, *, day0=False, audit=None):
    mode = trainer.config["cycle_protocol"]["recoupling"]
    if mode == "historical":
        return refresh_historical(trainer, direction, blocks, day0=day0)
    if mode == MODE:
        return refresh_exact(trainer, direction, blocks, day0=day0, smooth=True, audit=audit)
    if mode == "exact_step_matched":
        return refresh_exact(trainer, direction, blocks, day0=day0)
    raise ValueError(f"Unknown recoupling law: {mode}")
