"""Circular average-pooled logits -> tanh knots -> fixed periodic cubic -> clamp."""
import numpy as np
import torch
from torch import nn
from train_extended_dilated import ExtendedDilatedModel


def cubic_operator(n, stride, queries=None):
    """Four nonzero weights per row of a fixed, periodic Catmull-Rom operator.

    Knot positions are .5+j*K. The last-to-first gap uses the TRUE lap length,
    so non-divisible lengths are periodic rather than padded to a false period.
    Tangents use the secant between adjacent knots (nonuniform Catmull-Rom).
    """
    if n < 1 or stride < 1:
        raise ValueError('Positive lap length and stride required')
    positions = .5 + np.arange(0, n, stride, dtype=float)
    count = len(positions)
    q = np.arange(n, dtype=float) if queries is None else np.asarray(queries, dtype=float)
    q = q % n
    intervals = np.diff(np.r_[positions, positions[0]+n])
    j = np.floor((q-.5)/stride).astype(int) % count
    width = intervals[j]
    u = ((q-positions[j]) % n) / width
    h00, h10 = 2*u**3-3*u**2+1, u**3-2*u**2+u
    h01, h11 = -2*u**3+3*u**2, u**3-u**2
    before = intervals[(j-1) % count]
    after = intervals[(j+1) % count]
    weights = np.stack([-h10*width/(before+width),
                        h00-h11*width/(width+after),
                        h01+h10*width/(before+width),
                        h11*width/(width+after)], axis=-1)
    indices = np.stack([(j-1)%count, j, (j+1)%count, (j+2)%count], axis=-1)
    assert np.allclose(weights.sum(axis=-1), 1)
    return indices, weights


class PeriodicKnotHead(nn.Module):
    def __init__(self, stride):
        super().__init__()
        self.stride = int(stride)
        self._operators = {}

    def forward(self, logits):
        n = logits.shape[-1]
        key = (n, str(logits.device), logits.dtype)
        if key not in self._operators:
            k = self.stride
            # K samples centered at .5+j*K, with circular padding and stride K.
            pool = (np.arange(0, n, k)[:,None] + np.arange(1-k//2, 1-k//2+k)[None]) % n
            indices, weights = cubic_operator(n, k)
            self._operators[key] = (
                torch.tensor(pool, dtype=torch.long, device=logits.device),
                torch.tensor(indices, dtype=torch.long, device=logits.device),
                torch.tensor(weights, dtype=logits.dtype, device=logits.device))
        pool, indices, weights = self._operators[key]
        knots = logits[..., pool].mean(dim=-1).tanh()
        # Equivalent to multiplying by a fixed sparse interpolation matrix.
        interpolated = (knots[..., indices] * weights).sum(dim=-1)
        return interpolated.clamp(-1, 1)


class KnotRacelineModel(ExtendedDilatedModel):
    def __init__(self, in_channels, stride):
        super().__init__(in_channels, bounded=False)
        self.stride = int(stride)
        self.output_normalization = 'side_width'
        self.head = PeriodicKnotHead(stride)
        # Conv context plus neighbouring knots and their pooling support.
        self.context = 128 + 3*self.stride

    def forward(self, x):
        return self.head(super().forward(x))
