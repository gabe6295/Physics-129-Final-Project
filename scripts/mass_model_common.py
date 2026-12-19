"""Shared bin integrals and Poisson objective for the diphoton mass fits."""

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import xlogy


PEAK = (120., 130.)
SIDEBANDS = ((105., 120.), (130., 160.))
CATEGORIES = ("low", "high")
PIVOT = 125.
SCALE = 20.
CONTINUUM_NORM_BOUND = (-20., 25.)
CONTINUUM_SHAPE_BOUND = (-12., 12.)


def continuum_basis(edges, family):
    nodes, weights = leggauss(12)
    half_width = np.diff(edges)[:, None] / 2.
    points = ((edges[1:] + edges[:-1])[:, None] / 2.) + half_width * nodes
    scaled = (points - PIVOT) / SCALE
    if family == "exponential":
        features = scaled[..., None]
    elif family == "power_law":
        features = ((PIVOT / SCALE) * np.log(points / PIVOT))[..., None]
    elif family == "exponential_quadratic":
        features = np.stack((scaled, scaled**2), axis=-1)
    else:
        raise ValueError(f"Unknown continuum shape: {family}")
    return features, half_width * weights


def continuum(parameters, basis, fit_mask):
    """Return the bin integrals and Jacobian, normalized over the chosen bins."""
    features, weights = basis
    density = weights * np.exp(features @ parameters[1:])
    areas = density.sum(axis=1)
    derivative = np.einsum("bn,bnk->bk", density, features)
    norm = areas[fit_mask].sum()
    expected = np.exp(parameters[0]) * areas / norm
    shape_gradient = (np.exp(parameters[0]) / norm
                      * (derivative - areas[:, None] * derivative[fit_mask].sum(axis=0) / norm))
    return expected, np.column_stack((expected, shape_gradient))


def poisson_half_deviance(observed, expected):
    return float(np.sum(expected - observed + xlogy(observed, observed) - xlogy(observed, expected)))
