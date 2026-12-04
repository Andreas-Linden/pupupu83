"""Support mixture for the captured categorical next-state law, before KL evaluation."""
import numpy as np


MODE = "support_smoothed_exact_step"
EPSILON = 1e-3


def smooth_probabilities(probability):
    """Mix the complete admissible vocabulary, including currently zero-mass states."""
    probability = np.asarray(probability, dtype=np.float64)
    if probability.ndim < 1 or probability.shape[-1] < 1 or not np.isfinite(probability).all() or (probability < 0).any():
        raise ValueError("Invalid categorical next-state probability")
    mass = probability.sum(-1, keepdims=True)
    if not np.allclose(mass, 1, atol=2e-6, rtol=0):
        raise ValueError("Categorical next-state probabilities must sum to one")
    return (1 - EPSILON) * (probability / mass) + EPSILON / probability.shape[-1]
