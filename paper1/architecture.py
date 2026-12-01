"""Expand only the historical static FT width, depth and FFN parameters."""

from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

from disb_tabpc.model import Transformer as PilotTransformer, WithEMA as PilotEMA, modulate, zero_linear

class Block(nn.Module):
    def __init__(self, width, heads, hidden):
        super().__init__()
        if width % heads:
            raise ValueError("Widths must be divisible by the number of heads")
        self.heads, self.head_width = heads, width // heads
        self.norm_attention = nn.LayerNorm(width, elementwise_affine=False)
        self.norm_mlp = nn.LayerNorm(width, elementwise_affine=False)
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, width))
        self.condition = nn.Sequential(nn.SiLU(), zero_linear(width, 6 * width))

    def forward(self, x, time):
        a, b, g, c, d, h = self.condition(time).chunk(6, dim=-1)
        q, k, v = (v.reshape(x.shape[0], x.shape[1], self.heads, self.head_width).transpose(1, 2)
                   for v in self.qkv(modulate(self.norm_attention(x), a, b)).chunk(3, dim=-1))
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            attention = F.scaled_dot_product_attention(q, k, v)
        x = x + g[:, None] * self.output(attention.transpose(1, 2).reshape_as(x))
        return x + h[:, None] * self.mlp(modulate(self.norm_mlp(x), c, d))


class Transformer(PilotTransformer):
    def __init__(self, dimension, cards, shape):
        nn.Module.__init__(self)
        width, depth, heads, hidden = (shape[key] for key in ("d_model", "depth", "heads", "ffn_width"))
        self.freq = nn.Parameter(torch.randn(dimension, 16))
        self.numeric_weight = nn.Parameter(torch.empty(dimension, 33, width))
        self.numeric_bias = nn.Parameter(torch.zeros(dimension, width))
        nn.init.uniform_(self.numeric_weight, -33 ** -.5, 33 ** -.5)
        offsets = torch.tensor([0, *cards], dtype=torch.long).cumsum(0)[:-1]
        self.register_buffer("offsets", offsets, persistent=False)
        self.categories = nn.Embedding(sum(cards), width)
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        self.columns = nn.Parameter(torch.randn(dimension + len(cards), width) * .02)
        self.time = nn.Sequential(nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width))
        self.register_buffer("time_freq", torch.exp(-math.log(10000) * torch.arange(32) / 32), persistent=False)
        self.blocks = nn.ModuleList(Block(width, heads, hidden) for _ in range(depth))
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.modulation = nn.Sequential(nn.SiLU(), zero_linear(width, 2 * width))
        self.drift = nn.Parameter(torch.empty(dimension, width))
        nn.init.uniform_(self.drift, -width ** -.5, width ** -.5)
        self.drift_bias = nn.Parameter(torch.zeros(dimension))
        self.heads = nn.ModuleList(nn.Linear(width, card) for card in cards)

class WithEMA(PilotEMA):
    def __init__(self, dimension, cards, shape):
        nn.Module.__init__(self)
        self.live = Transformer(dimension, cards, shape)
        self.shadow = deepcopy(self.live).requires_grad_(False)
        self.register_buffer("updates", torch.zeros((), dtype=torch.long))
        self.rollout_with_ema = True


def network_factory(shape):
    """Use the archived class directly when the trunk is unchanged."""
    if shape == {"d_model": 128, "depth": 4, "heads": 4, "ffn_width": 512}:
        return PilotEMA

    def network(dimension, cards):
        return WithEMA(dimension, cards, shape)
    return network
