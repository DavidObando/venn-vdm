"""Range-safe reductions for nonempty, finite float64 outcome arrays."""

import math

import numpy as np


def mean(values):
    with np.errstate(over="ignore", invalid="ignore"):
        result = float(values.mean())
    if math.isfinite(result):
        return result
    scale = np.abs(values).max()
    return float((values / scale).mean() * scale)


def spread(values):
    if values.size == 1:
        return 0.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        result = float(values.std())
    if math.isfinite(result) and (result > 0 or np.all(values == values.flat[0])):
        return result
    # Squared deviations can overflow or round to zero even when the standard deviation fits.
    scale = float(np.abs(values).max())
    if scale == 0:
        return 0.
    return scale * min(1., float((values / scale).std()))
