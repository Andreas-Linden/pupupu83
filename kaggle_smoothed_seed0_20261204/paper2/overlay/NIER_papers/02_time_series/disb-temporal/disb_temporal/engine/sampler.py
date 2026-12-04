"""Single-bank Protocol A inference with separate continuous and categorical RNG."""
import numpy as np
import torch

from ..core.bridges import K, READOUTS, draw_category, product, random_tensor, step_probabilities


def stream(device, seed):
    where = device if device.type == "cuda" else torch.device("cpu")
    return torch.Generator(device=where).manual_seed(seed)


def clocks(fibers, mask):
    """Match audited Rossmann calendar encoding and use relative positions elsewhere."""
    steps = torch.arange(mask.shape[-1], device=mask.device).float() / max(mask.shape[-1] - 1, 1)
    if fibers.shape[-1] == 2:
        return fibers[..., 0].float() / 60, fibers[..., 1].long()
    if fibers.shape[-1] == 1:
        return steps.expand(mask.shape), fibers[..., 0].long()
    return steps.expand(mask.shape), torch.zeros_like(mask, dtype=torch.long)


def history(x, c, day, weekday, source_index, lag):
    raw = source_index[:, None] - torch.arange(lag - 1, -1, -1, device=x.device)
    idx = raw.clamp_min(0)
    row = torch.arange(len(x), device=x.device)[:, None]
    return x[row, idx], c[row, idx], day[row, idx], weekday[row, idx], raw >= 0


@torch.no_grad()
def euler(net, x, c, day, weekday, mask, *, sigma, alpha, cards,
          readout, continuous, categorical, past=None, terminal=True, observe_terminal=None):
    net.eval()
    for k in range(K):
        t = x.new_full((len(x),), k / K)
        if x.ndim == 3:
            drift, logits = net(x, c, t, day, weekday, mask)
        elif past is None:
            drift, logits = net(x, c, t, day, weekday)
        else:
            drift, logits = net(x, c, t, day, weekday, *past)
        x = x + drift.float() / K
        capture = observe_terminal is not None and k == K - 1
        if capture:
            terminal_mean = x
            terminal_weights = []
        if x.shape[-1] and (readout == "noise_on" or k < K - 1 or not terminal):
            x = x + sigma * K**-.5 * random_tensor(x.shape, x, continuous, normal=True)
        x = x.masked_fill(~mask.unsqueeze(-1), 0)
        u = x.new_full((int(mask.sum().item()),), k / K)
        for index, states in enumerate(cards):
            probs = step_probabilities(c[..., index][mask], logits[index][mask].float().softmax(-1),
                                       u, states, alpha, 1.)
            if capture:
                terminal_weights.append(probs)
            c[..., index][mask] = draw_category(probs, categorical)
        if capture:
            observe_terminal(terminal_mean, mask, terminal_weights)
    return x, c


def count_greedy(row_ids, mask):
    """Greedy nonoverlapping natural TEST paths, matching the evaluator's population."""
    used = set()
    count = 0
    for ids, valid in zip(row_ids, mask):
        path = {int(i) for i in ids[valid]}
        if path and not path & used:
            used.update(path)
            count += 1
    return count


@torch.no_grad()
def generate(bundle, trained, *, readout, count=None, batch_size=None):
    if readout not in READOUTS:
        raise ValueError(f"Unknown terminal readout: {readout}")
    count = count if count is not None else count_greedy(bundle.test.row_ids, bundle.test.mask)
    if count < 1 or (batch_size is not None and batch_size < 1):
        raise ValueError("Need a nonempty generated draw and positive batch size")
    device = trained.device
    seed = trained.seed * 10_000 + 20261129
    fiber_rng = np.random.default_rng(seed)
    selected = fiber_rng.choice(len(bundle.train.x), size=count, replace=True)
    fibers = torch.as_tensor(bundle.train.fibers[selected], device=device)
    mask = torch.as_tensor(bundle.train.mask[selected], device=device)
    length = mask.sum(-1)
    dx = bundle.train.x.shape[-1]
    dc = bundle.train.c.shape[-1]
    x = torch.zeros((count, bundle.window, dx), dtype=torch.float32, device=device)
    c = torch.zeros((count, bundle.window, dc), dtype=torch.long, device=device)
    day, weekday = clocks(fibers, mask)
    for n in torch.unique(length).tolist():
        for batch, ids in enumerate(torch.where(length == n)[0].split(batch_size or trained.batch)):
            # Equal-length batching skips the terminal Gaussian without shifting any later path draws.
            x_rng = stream(device, seed + 10 + 2 * batch + 1_000_000 * n)
            c_rng = stream(device, seed + 11 + 2 * batch + 1_000_000 * n)
            if trained.family == "window_axial":
                left, start = product(x[ids], c[ids], trained.cards, x_rng, c_rng)
                x[ids], c[ids] = euler(trained.nets["forward"], left.masked_fill(~mask[ids, :, None], 0),
                                         start.masked_fill(~mask[ids, :, None], 0), day[ids], weekday[ids], mask[ids],
                                         sigma=trained.sigma, alpha=trained.alpha, cards=trained.cards,
                                         readout=readout, continuous=x_rng, categorical=c_rng)
                continue
            valid = torch.ones(len(ids), dtype=torch.bool, device=device)
            left, start = product(x[ids, 0], c[ids, 0], trained.cards, x_rng, c_rng)
            x[ids, 0], c[ids, 0] = euler(trained.nets["day0_forward"], left, start, day[ids, 0], weekday[ids, 0], valid,
                                          sigma=trained.day0_sigma, alpha=1., cards=trained.cards,
                                          readout=readout, continuous=x_rng, categorical=c_rng, terminal=n == 1)
            for knot in range(1, n):
                past = history(x[ids], c[ids], day[ids], weekday[ids], torch.full_like(ids, knot - 1), trained.lag)
                anchor = trained.anchor[0] + (past[0] * past[-1][..., None] * trained.anchor[1:]).sum(1)
                x[ids, knot], c[ids, knot] = euler(trained.nets["forward"], anchor, c[ids, knot - 1].clone(),
                                                    day[ids, knot], weekday[ids, knot], valid,
                                                    sigma=trained.sigma, alpha=trained.alpha, cards=trained.cards,
                                                    readout=readout, continuous=x_rng, categorical=c_rng,
                                                    past=past, terminal=knot == n - 1)
    return {k: v.cpu().numpy() for k, v in dict(x=x, c=c, mask=mask, fibers=fibers).items()}
