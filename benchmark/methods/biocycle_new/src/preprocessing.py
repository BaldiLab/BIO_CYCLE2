"""Per-curve normalization for complete finite measurements."""
import numpy as np


def _values(data):
    values = np.asarray(data)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError('Expected a two-dimensional nonempty-time array')
    if not np.isfinite(values).all():
        raise ValueError('Normalization only accepts finite measured values')
    return values


def constant_safe(data):
    """Only strictly constant raw rows differ; no epsilon or dtype conversion."""
    values = _values(data)
    inputs_mean = np.expand_dims(values.mean(axis=1), 1)
    inputs_std = np.expand_dims(values.std(axis=1), 1)
    inputs_std[inputs_std == 0] = 1.0
    constant = np.all(values == values[:, :1], axis=1)
    inputs_mean[constant, 0] = values[constant, 0]
    inputs_std[constant, 0] = 1.0
    normalized = (values - inputs_mean) / inputs_std
    normalized[constant] = 0.0
    return normalized
