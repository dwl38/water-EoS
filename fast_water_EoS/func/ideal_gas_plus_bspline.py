"""
A 2D B-spline of arbitrary order, plus an ideal gas part.
"""

import numpy as np
from . import FITTING_TAGS
from .bspline import BSpline


class IdealGasPlusBSpline(BSpline):
    """Hybrid of `IdealGas` and `BSpline` classes. See documentations
    separately."""

    def __init__(self, dof: int | float = 6, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._dof = float(dof)


    def _analytic_terms(self, x, y, derivs):
        terms = {
            (0, 0): np.log(x) + (0.5 * self._dof * np.log(y)),
            (1, 0): 1.0 / x,
            (0, 1): 0.5 * self._dof / y,
            (2, 0): -1.0 / (x**2),
            (1, 1): np.zeros_like(x),
            (0, 2): -0.5 * self._dof / (y**2),
        }
        return np.asarray([terms.get(d, np.zeros_like(x)) for d in derivs])


    def _get_zero_offset(self, x, y, data_tags):
        results = np.zeros_like(x)
        for tag in FITTING_TAGS.values():
            idx = (data_tags == tag)
            if np.count_nonzero(idx) < 1:
                continue
            if tag == FITTING_TAGS['f']:
                results[idx] = (np.log(x[idx])
                                + (self._dof * np.log(y[idx]) / 2.0))
            elif tag == FITTING_TAGS['xdfdx']:
                results[idx] = 1.0
            elif tag == FITTING_TAGS['ydfdy']:
                results[idx] = self._dof / 2.0
            elif tag == FITTING_TAGS['y2ddfdyy']:
                results[idx] = -self._dof / 2.0
            elif tag == FITTING_TAGS['xdfdx-xyddfdxy']:
                results[idx] = 1.0
        return results


    def get_params(self, prefix=''):
        params = super().get_params(prefix)
        params[prefix + 'dof'] = float(self._dof)
        return params


    def load_params(self, params, prefix=''):
        super().load_params(params, prefix)
        self._dof = float(params[prefix + 'dof'])
        