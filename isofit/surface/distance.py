"""Distances between a reference spectrum and the means of a surface prior."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def euclidean_distance(lamb_ref, mus):
    return np.sum(np.power(lamb_ref[np.newaxis, :] - mus, 2), axis=1)


def spectral_angle_distance(lamb_ref, mus):
    cos_theta = np.einsum("k,ik->i", lamb_ref, mus) / (
        np.linalg.norm(lamb_ref) * np.linalg.norm(mus, axis=1)
    )

    return np.arccos(np.clip(cos_theta, -1.0, 1.0))


def spectral_gradient_angle(lamb_ref, mus, wl, sigma=2):
    def gradient(val):
        return np.gradient(gaussian_filter1d(val, sigma=sigma), wl)

    grads = np.array([gradient(mu) for mu in mus])

    return spectral_angle_distance(gradient(lamb_ref), grads)
