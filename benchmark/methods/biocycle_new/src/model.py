"""New BioCycle networks (input: n values followed by n masks): FlattenPoolClassifier (p-value) and FlattenPoolPeriod
(period only), both on Luoyuan's flatten_pool trunk (section at the end). The trunk below is shared.

Based on Luoyuan's delivered SmallTransformer (transformer-delivery-20261117-9d679e6a/src/model.py). Benchmark
changes: the feed-forward activation is SPLASH (3 hinges, as in BioCycle.py's nnet_models.SPLASH) instead of GELU,
one SPLASH per layer; LayerNorm is kept (no batch norm). SmallTransformerPeriod has the same trunk and the output
head of BioCycle.py's BioCyclePeriodPhaseNet: 3 linear outputs = period (hours) and the sine and cosine of the
phase (tanh, then scaled to unit length).

SmallTransformerPeriod is kept only as the base class of the flatten_pool networks (it fixes the order in which
parameters are created, hence the initial weights for a given seed). The earlier SmallTransformer networks and this
file's earlier version are archived in ../../../../benchmark_archive_20261119/.
"""
import math

import numpy as np
import torch
from torch import nn


class SPLASH(nn.Module):
    """Copied from BioCycle.py's utils/nnet_models.py (SPLASH activation, Tavakoli et al. 2020)."""

    def __init__(self, num_hinges: int = 3):
        super().__init__()
        assert num_hinges > 0 and (num_hinges + 1) % 2 == 0
        self.num_hinges = num_hinges
        self.num_each_side = int((num_hinges + 1) / 2)
        self.hinges = list(np.linspace(0, 2.5, self.num_each_side))
        self.coeffs_right = nn.Parameter(torch.cat((torch.ones(1), torch.zeros(self.num_each_side - 1))))
        self.coeffs_left = nn.Parameter(torch.zeros(self.num_each_side))

    def forward(self, x):
        output = torch.zeros_like(x)
        for idx in range(self.num_each_side):
            output = output + self.coeffs_right[idx] * torch.clamp(x - self.hinges[idx], min=0)
        for idx in range(self.num_each_side):
            output = output + self.coeffs_left[idx] * torch.clamp(-x - self.hinges[idx], min=0)
        return output


class _Trunk(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n
        self.input_projection = nn.Linear(2, 64)
        position = torch.arange(n, dtype=torch.float32).unsqueeze(1)
        frequency = torch.exp(torch.arange(0, 64, 2, dtype=torch.float32) * (-math.log(10000.0) / 64))
        encoding = torch.zeros(n, 64)
        encoding[:, 0::2] = torch.sin(position * frequency)
        encoding[:, 1::2] = torch.cos(position * frequency)
        self.register_buffer('positional_encoding', encoding.unsqueeze(1))
        # Each layer is built separately (TransformerEncoder's clone would give identical initial parameters).
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128, dropout=0.0, activation=SPLASH(3),
                                       batch_first=False, norm_first=True)
            for _ in range(2)
        ])
        self.final_norm = nn.LayerNorm(64)

    def encode(self, inputs):
        if inputs.ndim != 2 or inputs.shape[1] != 2 * self.n:
            raise ValueError('Expected batch x 2n: values followed by masks')
        tokens = torch.stack((inputs[:, :self.n], inputs[:, self.n:]), dim=-1)
        hidden = self.input_projection(tokens).transpose(0, 1)  # sequence-first
        hidden = hidden + self.positional_encoding
        for layer in self.layers:  # the mask is a token feature; no attention mask
            hidden = layer(hidden)
        return self.final_norm(hidden.mean(dim=0))


class SmallTransformerPeriod(_Trunk):
    """Period and phase network: outputs [period, sin(phase), cos(phase)] (head as in BioCyclePeriodPhaseNet)."""

    def __init__(self, n):
        super().__init__(n)
        self.lin_out = nn.Linear(64, 3)

    def forward(self, inputs):
        x = self.lin_out(self.encode(inputs))
        sc = torch.tanh(x[:, 1:])
        norm = torch.sqrt(sc[:, 0] ** 2 + sc[:, 1] ** 2)
        return torch.stack((x[:, 0], sc[:, 0] / norm, sc[:, 1] / norm), dim=1)


# --- flatten_pool networks (current benchmark architecture, 2026-11-19) -------------------------------------------
# Luoyuan's flatten_pool (sherpa-best-models-review-20261119-909fea93/source/architecture_models.py): the same 64-wide
# 2-layer encoder as above, but instead of averaging the n token states, the ordered n x 64 states are flattened and
# projected linearly to 64 (Linear(n*64, 64), no added activation) before the final LayerNorm. Parameters are created in
# the same order as her build_model('flatten_pool') (trunk, Linear(64, 3), flatten projection), so a given torch seed
# gives the same initial trunk; the head is then replaced. Dropout is set on every nn.Dropout and on attention.


def _set_dropout(model, p):
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = float(p)
        if isinstance(m, nn.MultiheadAttention):
            m.dropout = float(p)
    return model


class _FlattenTrunk(SmallTransformerPeriod):
    def __init__(self, n, dropout=0.0):
        super().__init__(n)  # trunk + Linear(64, 3), as in her construction order
        self.flatten_projection = nn.Linear(n * 64, 64)

    def encode(self, inputs):
        if inputs.ndim != 2 or inputs.shape[1] != 2 * self.n:
            raise ValueError('Expected batch x 2n: values followed by masks')
        tokens = torch.stack((inputs[:, :self.n], inputs[:, self.n:]), dim=-1)
        hidden = self.input_projection(tokens).transpose(0, 1) + self.positional_encoding
        for layer in self.layers:
            hidden = layer(hidden)
        flat = hidden.transpose(0, 1).reshape(inputs.shape[0], self.n * 64)
        return self.final_norm(self.flatten_projection(flat))


class FlattenPoolPeriod(_FlattenTrunk):
    """Manuscript period network: flatten_pool trunk, ONE linear output unit = period (hours). Phase, amplitude are
    derived from the period afterwards (score_biocycle_new.py)."""

    def __init__(self, n, dropout=0.05):
        super().__init__(n)
        self.lin_out = nn.Linear(64, 1)
        _set_dropout(self, dropout)

    def forward(self, inputs):
        return self.lin_out(self.encode(inputs))[:, 0]


class FlattenPoolClassifier(_FlattenTrunk):
    """Periodic/aperiodic classifier with the same flatten_pool trunk: sigmoid periodicity score."""

    def __init__(self, n, dropout=0.0):
        super().__init__(n)
        del self.lin_out
        self.classifier = nn.Linear(64, 1)
        _set_dropout(self, dropout)

    def forward(self, inputs):
        return torch.sigmoid(self.classifier(self.encode(inputs)))
