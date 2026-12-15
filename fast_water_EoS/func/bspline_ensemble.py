"""
An ensemble of 2D B-splines.
"""

import numpy as np
from typing import Callable
from .bspline import BSpline, eval_tensor_spline
from .._typing import Array1D, Array2D, Array3D, RealInput, IntPair
from ..misc import broadcast_and_flatten


class BSplineEnsemble:
    """An ensemble of `N_models` many BSplines sharing the same knots, but
    with differing coefficients."""

    _TARGET_CHUNK_SIZE = 2_000_000

    def __init__(self, template: BSpline, coeffs: Array3D):
        self._template = template
        self._coeffs = np.asarray(coeffs, dtype=float)
        self._stacks = dict()


    def eval_derivs(self, x, y, derivs=[(0, 0),]):
        """Like `BSpline.eval_derivs(...)`, but returns an array of shape
        `(N_derivs, N_points, N_models)` for the derivatives of each member.
        """
        t = self._template
        x, y = broadcast_and_flatten(x, y)
        derivs = tuple((int(dx), int(dy)) for dx, dy in derivs)
        if derivs not in self._stacks:
            self._stacks[derivs] = t._make_deriv_coeff_stacks(
                np.moveaxis(self._coeffs, 0, -1), derivs,
            )
        values = eval_tensor_spline(
            x, y, t._xknots, t._yknots, t._px, t._py,
            np.asarray(derivs, dtype=np.int64), self._stacks[derivs],
        )
        return values + np.asarray(t._analytic_terms(x, y, derivs))[:,:,None]


    def std(
            self,
            x: RealInput,
            y: RealInput,
            derivs: list[IntPair],
            func: Callable[..., Array2D],
        ) -> Array1D:
        """Returns the standard deviation, over all members, of a function of
        the spline derivatives.

        Parameters
        ----------
        x, y : array_like of floats of shape (N_points,)
            x- and y-coordinates to evaluate at.
        derivs : sequence of (int, int) of length N_derivs
            Each entry `(k, l)` corresponds to the mixed partial derivative
            `(∂/∂x)ᵏ(∂/∂y)ˡf` required by `func`.
        func : callable, optional
            The function of spline derivatives, to evaluate the ensemble
            standard deviation of. The expected call signature is `func(x, y,
            *vals)`, where each entry of `vals` is the corresponding partial
            derivative from `derivs`, of shape `(N_points, N_models)`. Should
            return an output of shape `(N_points, N_models)`.

        Returns
        -------
        std : ndarray of shape (N_points,)
            The ensemble standard deviation of `func(x, y, *vals)`.
        """
        x, y = broadcast_and_flatten(x, y)
        N = x.shape[0]
        M = self._coeffs.shape[0]
        chunk = max(256, self._TARGET_CHUNK_SIZE // (M * len(derivs)))
        result = np.empty(N)
        for start in range(0, N, chunk):
            sl = slice(start, start + chunk)
            d = self.eval_derivs(x[sl], y[sl], derivs)
            q = func(x[sl,None], y[sl,None], *d)
            result[sl] = np.std(q, axis=1)
        return result

        