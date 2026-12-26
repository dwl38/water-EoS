"""
Subpackage related to the implementation of pure numerical functions over two
variables.

The base class of `DifferentiableFunc` is an interface representing a real
function f(x, y), which is twice-differentiable with continuous second
derivatives. The value of the function f(x, y), as well as its first and
second partial derivatives, can be evaluated at any point or sequence of
points by calling the relevant methods, such as `dfdx(x, y)` or `ddfdxy(x,
y)`. Note that the returned values may contain NaNs to signal out-of-bounds
evaluation. There is also a generic `eval_derivs(...)` method, which allows
multiple partial derivatives to be computed in parallel.

The `DifferentiableFunc` is further divided into two subclasses, namely:

- `ParameterizableFunc`, representing a flexible functional form that can be
fitted to data using the `fit(...)` method. It also supplies a `get_params()`
method, which extracts the function's internal representation as a dict, and a
corresponding `load_params(...)` method, which reconstructs the function from
said dict.

- `FixedFunc`, representing a fixed functional form. This subclass mostly
exists as an internal hook.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Any
from .._typing import Array1D, Array2D, Array1DInts, RealInput, IntPair
from ..misc import broadcast_and_flatten

FITTING_TAGS = {
    'f': 0,
    'xdfdx': 1,
    'ydfdy': 2,
    'x2ddfdxx': 3,
    'y2ddfdyy': 4,
    'xdfdx-xyddfdxy': 5,
}
"""Integer tags indicating which data type to fit to."""


class DifferentiableFunc(ABC):
    """Represents a real function f(x, y), which is twice-differentiable with
    continuous second derivatives."""

    @abstractmethod
    def f(self, x: RealInput, y: RealInput) -> Array1D:
        """Returns `f` at the given `(x, y)` points."""
        ...

    @abstractmethod
    def dfdx(self, x: RealInput, y: RealInput) -> Array1D:
        """Returns `∂f/∂x` at the given `(x, y)` points."""
        ...

    @abstractmethod
    def dfdy(self, x: RealInput, y: RealInput) -> Array1D:
        """Returns `∂f/∂y` at the given `(x, y)` points."""
        ...

    @abstractmethod
    def ddfdxx(self, x: RealInput, y: RealInput) -> Array1D:
        """Returns `∂²f/∂x²` at the given `(x, y)` points."""
        ...

    @abstractmethod
    def ddfdxy(self, x: RealInput, y: RealInput) -> Array1D:
        """Returns `∂²f/∂x∂y` at the given `(x, y)` points."""
        ...

    @abstractmethod
    def ddfdyy(self, x: RealInput, y: RealInput) -> Array1D:
        """Returns `∂²f/∂y²` at the given `(x, y)` points."""
        ...

    @abstractmethod
    def eval_derivs(
            self,
            x: RealInput,
            y: RealInput,
            derivs: list[IntPair] = [(0, 0),],
        ) -> Array2D:
        """Returns the partial derivatives of `f` at the given `(x, y)`
        points.
        
        Parameters
        ----------
        x, y : array_like of floats of shape (N_points,)
            x- and y-coordinates to evaluate at.
        derivs : sequence of (int, int) of length N_derivs, optional
            Each entry `(k, l)` corresponds to the mixed partial derivative
            `(∂/∂x)ᵏ(∂/∂y)ˡf`. Defaults to `[(0, 0),]`, i.e. direct evaluation
            of `f(x, y)` without differentiation.

        Returns
        -------
        values : ndarray of shape (N_derivs, N_points)
            The mixed partial derivatives of the specified orders, evaluated
            at the specified points.
        """
        ...


class ParameterizableFunc(DifferentiableFunc):
    """Represents a flexible functional form f(x, y), which may be fitted to
    input data."""

    @abstractmethod
    def get_params(self, prefix: str = '') -> dict[str, Any]:
        """Returns the internal representation parameters as a dict, such that
        the full state of the function can be restored using the
        `load_params(...)` method."""
        ...
    
    @abstractmethod
    def load_params(self, params: dict[str, Any], prefix: str = '') -> None:
        """Loads the internal representation parameters from a dict, such that
        the full state of the function can be restored from the dict returned
        by the `get_params()` method."""
        ...

    @abstractmethod
    def fit(
            self,
            x: Array1D,
            y: Array1D,
            data: Array1D,
            data_err: Array1D,
            data_tags: Array1DInts = 0,
        ) -> None:
        """Fits this function to a set of known values.

        Parameters
        ----------
        x, y : array_like of floats of shape (N_data,)
            x- and y-coordinates of the input data.
        data : array_like of floats of shape (N_data,)
            Known values at the given data points to be fitted to.
        data_err : array_like of floats of shape (N_data,)
            Uncertainties of the given data points; assumed to be independent,
            and numerically equal to the standard deviation. The least-squares
            fitting problem is normalized using inverse variance weightage, so
            it is important that `data_err` has realistic positive values.
        data_tags : array_like of int of shape (N_data,), optional
            String tags denoting which type of data was provided in `data`.
            Each tag must be one of the values in `FITTING_TAGS`.
        """
        ...


class FixedFunc(DifferentiableFunc):
    """Internal hook for the `derivs(...)` method."""

    def __init__(self):
        self._DERIV_METHODS = {
            (0, 0): self.f,
            (1, 0): self.dfdx,
            (0, 1): self.dfdy,
            (2, 0): self.ddfdxx,
            (1, 1): self.ddfdxy,
            (0, 2): self.ddfdyy,
        }

    def eval_derivs(self, x, y, derivs=[(0, 0),]):
        x, y = broadcast_and_flatten(x, y)
        return np.asarray([self._DERIV_METHODS[d](x, y) for d in derivs])
