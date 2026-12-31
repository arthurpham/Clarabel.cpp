"""Descriptive timing intervals for alternating two-solver comparisons."""

import numpy as np


def paired_interval(candidate, reference):
    """Resample adjacent pairs together, preserving both execution orders."""
    if len(candidate) != len(reference) or len(candidate) % 2:
        raise ValueError("Expected equal counts of alternating time pairs")
    cycles = len(candidate) // 2
    samples = np.asarray([candidate, reference], dtype=float).reshape(2, cycles, 2)
    if not np.isfinite(samples).all() or np.any(samples <= 0):
        raise ValueError("Expected finite, positive durations")
    # Two or four cycles from a long-running case give little information
    # about either tail. Keep reporting the medians and the original data.
    if cycles < 6:
        return None, None
    rng = np.random.default_rng(42)
    ratios = np.empty(2048)
    # Bound temporary storage even for a large explicit --repeats value.
    batch = max(1, 262144 // cycles)
    for start in range(0, len(ratios), batch):
        block = ratios[start:start + batch]
        indices = rng.integers(cycles, size=(len(block), cycles))
        a, b = np.median(samples[:, indices], axis=(2, 3))
        block[:] = a / b
    low, high = np.quantile(ratios, [.025, .975])
    return float(low), float(high)
