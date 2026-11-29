"""The perception network: a small 1D convolutional net over the 72 bins.

The scan wraps around (bin 71 is next to bin 0), so the convolutions use
circular padding. Training uses PyTorch; the trained weights are saved to an
.npz file and run with plain numpy (forward_numpy), so the model could run on
the robot's Raspberry Pi without PyTorch installed.
"""

import numpy as np
import torch
from torch import nn

from ml_navigation.perception.data import N_BINS, N_GAP

HIDDEN = 192
CONV = (32, 64, 64)
KERNEL = 5


class PerceptionNet(nn.Module):
    def __init__(self):
        super().__init__()
        chans = (2,) + CONV
        self.convs = nn.ModuleList(
            nn.Conv1d(chans[i], chans[i + 1], KERNEL, padding=KERNEL // 2,
                      padding_mode="circular") for i in range(len(CONV)))
        self.fc = nn.Linear(CONV[-1] * N_BINS, HIDDEN)
        self.path = nn.Linear(HIDDEN, 1)
        self.nearest = nn.Linear(HIDDEN, 1)
        self.direction = nn.Linear(HIDDEN, 2)
        self.gap = nn.Linear(HIDDEN, N_GAP + 1)       # +1 for "no gap"

    def forward(self, x):
        for conv in self.convs:
            x = torch.nn.functional.gelu(conv(x))
        h = torch.nn.functional.gelu(self.fc(x.flatten(1)))
        return {"path": self.path(h).squeeze(-1),
                "nearest": self.nearest(h).squeeze(-1),
                "direction": self.direction(h),
                "gap": self.gap(h)}


def save_numpy(model, path):
    """Saves the weights as plain arrays for forward_numpy()."""
    arrays = {}
    for i, conv in enumerate(model.convs):
        arrays[f"conv{i}_w"] = conv.weight.detach().numpy()
        arrays[f"conv{i}_b"] = conv.bias.detach().numpy()
    for name in ("fc", "path", "nearest", "direction", "gap"):
        layer = getattr(model, name)
        arrays[f"{name}_w"] = layer.weight.detach().numpy()
        arrays[f"{name}_b"] = layer.bias.detach().numpy()
    np.savez(path, **arrays)


def _gelu(x):
    """GELU as PyTorch computes it by default: x * Phi(x)."""
    return 0.5 * x * (1.0 + _erf(x / np.sqrt(2.0)))


def _erf(x):
    # Abramowitz-Stegun 7.1.26, accurate to about 1.5e-7, no scipy needed.
    sign = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741
            + t * (-1.453152027 + t * 1.061405429))))
    return sign * (1.0 - poly * np.exp(-ax * ax))


def forward_numpy(weights, x):
    """Runs the network with numpy only.

    Args:
        weights: dict from np.load() of a file written by save_numpy().
        x: array of shape (2, 72) or (N, 2, 72).

    Returns:
        dict with path, nearest (N,), direction (N, 2), gap (N, N_GAP + 1).
    """
    x = np.asarray(x, dtype=np.float32)
    single = x.ndim == 2
    if single:
        x = x[None]
    for i in range(len(CONV)):
        w, b = weights[f"conv{i}_w"], weights[f"conv{i}_b"]        # (out, in, k)
        pad = KERNEL // 2
        xp = np.pad(x, ((0, 0), (0, 0), (pad, pad)), mode="wrap")
        windows = np.stack([xp[:, :, k:k + N_BINS] for k in range(KERNEL)],
                           axis=-1)                                  # (N, in, L, k)
        x = np.einsum("nilk,oik->nol", windows, w) + b[None, :, None]
        x = _gelu(x)
    h = _gelu(x.reshape(len(x), -1) @ weights["fc_w"].T + weights["fc_b"])
    out = {
        "path": (h @ weights["path_w"].T + weights["path_b"])[:, 0],
        "nearest": (h @ weights["nearest_w"].T + weights["nearest_b"])[:, 0],
        "direction": h @ weights["direction_w"].T + weights["direction_b"],
        "gap": h @ weights["gap_w"].T + weights["gap_b"],
    }
    return out
