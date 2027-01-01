"""
Helpers for constructing convex hulls for limited fitting data along a 2D
surface, and uncertainty scaling.
"""

import numpy as np
from typing import Callable
from scipy.spatial import Delaunay
from .misc import geom_mean
from ._typing import Array1D, Array2D


def hull_equations(points: Array2D, triangulation: Delaunay) -> Array2D:
    """Returns the half-planes bounding the convex hull of `points`.

    Parameters
    ----------
    points : ndarray of shape (N_points, 2)
        The points `(x, y)` to find the convex hull of.
    triangulation : scipy.spatial.Delaunay
        Delaunay triangulation of `points`.

    Returns
    -------
    eqns : ndarray of shape (N_edges, 3)
        Convex hull equations `(n_x, n_y, c)` for each hull edge, with unit
        normal `n`, such that points inside the hull satisfy `n·(x, y) + c ≤
        0`.
    """
    edges = triangulation.convex_hull
    edge_vec = points[edges[:,1]] - points[edges[:,0]]
    normals = np.column_stack([edge_vec[:,1], -edge_vec[:,0]])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    offsets = -np.einsum('ij,ij->i', normals, points[edges[:,0]])
    edge_CoM = np.mean(points[np.unique(edges)], axis=0)
    sign_flip = (((normals @ edge_CoM) + offsets) > 0)
    normals[sign_flip] *= -1
    offsets[sign_flip] *= -1
    return np.column_stack([normals, offsets])


def area_weighted_mean(
        points: Array2D, triangulation: Delaunay, values: Array1D,
    ) -> float:
    """Returns the mean of `values`, weighted by area. This is a rough
    approximation of the integral of `values` over the convex hull of
    `points`, divided by said convex hull's area.

    Parameters
    ----------
    points : ndarray of shape (N_points, 2)
        The points `(x, y)` to integrate over.
    triangulation : scipy.spatial.Delaunay
        Delaunay triangulation of `points`.
    values : ndarray of shape (N_points,)
        Values at each of the points.
    """
    s = triangulation.simplices
    p0, p1, p2 = points[s[:,0]], points[s[:,1]], points[s[:,2]]
    areas = 0.5 * np.abs(
        (((p1[:,0] - p0[:,0]) * (p2[:,1] - p0[:,1]))
         - ((p2[:,0] - p0[:,0]) * (p1[:,1] - p0[:,1]))),
    )
    weights = np.zeros(points.shape[0], dtype=float)
    for k in range(3):
        np.add.at(weights, s[:,k], areas / 3.0)
    valid = np.isfinite(values)
    return float(np.dot(weights[valid], values[valid])
                 / np.sum(weights[valid]))


def in_hull(x: Array1D, y: Array1D, eqns: Array2D | None) -> Array1D:
    """Returns a boolean mask of the points `(x, y)` lying inside the region
    bounded by the half-planes `eqns`."""
    if eqns is None:
        return np.full(np.shape(x), True)
    points = np.column_stack([x, y])
    signed_dist = (points @ eqns[:,:-1].T) + eqns[:,-1]
    return np.all(signed_dist < 1.0e-12, axis=1)


def uncertainty_multiplier(
        pairs: list[tuple[Array1D, Callable]], *coords: Array1D,
    ) -> float:
    """Returns the scaling factor for model uncertainties, to be consistent
    with fitting data uncertainties.

    Parameters
    ----------
    pairs : sequence of (array_like, Callable)
        Each entry `(obs_err, pred_err)` holds the uncertainties of some
        observable in the data, and the method predicting the corresponding
        model uncertainties, called as `pred_err(*coords)`.
    *coords : array_like
        The data points, in the coordinates expected by `pred_err`.

    Returns
    -------
    multiplier : float
        Geometric mean over `pairs` of the geometric mean of `obs_err /
        pred_err` over the data points, but no smaller than 1.0.
    """
    ratios = []
    for obs_err, pred_err in pairs:
        unc_ratios = obs_err / pred_err(*coords)
        idx = np.isfinite(unc_ratios)
        if np.count_nonzero(idx) < 4:
            ratios.append(1.0)
        else:
            ratios.append(geom_mean(unc_ratios[idx]))
    return max(geom_mean(ratios), 1.0)
