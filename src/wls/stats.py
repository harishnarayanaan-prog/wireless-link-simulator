"""Statistical confidence intervals for Monte-Carlo bit/symbol error rates."""

from __future__ import annotations

import math


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Compute the Wilson score interval for a binomial proportion k / n.

    Args:
        k: Number of observed events (e.g., bit errors), 0 <= k <= n.
        n: Total number of trials (e.g., transmitted bits), n > 0.
        z: Standard normal quantile for the desired two-sided confidence level
           (default 1.95996... corresponds to 95% confidence).

    Returns:
        (p_hat, lower, upper) where p_hat = k / n.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if k < 0 or k > n:
        raise ValueError(f"k must be in [0, n], got k={k}, n={n}")
    if z <= 0.0:
        raise ValueError(f"z must be positive, got {z}")

    p_hat = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half_width = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n)) / n)
    lower = 0.0 if k == 0 else max(0.0, min(p_hat, center - half_width))
    upper = 1.0 if k == n else min(1.0, max(p_hat, center + half_width))
    return p_hat, lower, upper
