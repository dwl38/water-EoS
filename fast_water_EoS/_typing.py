"""
Common shared types.
"""

import numpy as np
from typing import Any
from numpy._typing import _AnyShape

type RealInput = np.ndarray[_AnyShape, np.dtype[float]] | float

type Array1D = np.ndarray[tuple[int], np.dtype[float]]
type Array2D = np.ndarray[tuple[int, int], np.dtype[float]]
type Array3D = np.ndarray[tuple[int, int, int], np.dtype[float]]
type Array4D = np.ndarray[tuple[int, int, int, int], np.dtype[float]]

type Array1DInts = np.ndarray[tuple[int], np.dtype[int]]

type IntPair = tuple[int, int]


def castable(x: Any, t: type) -> bool:
    """Checks if `x` can be safely cast to the desired type."""
    try:
        t(x)
        return isinstance(t, type)
    except (ValueError, TypeError):
        return False


def coerce_to_int_pair(x: Any) -> IntPair:
    """Attempts to coerce `x` into a pair of integers."""
    try:
        n = int(x)
        return n, n
    except (ValueError, TypeError):
        pass
    if not isinstance(x, str):
        try:
            a, b = x
            return int(a), int(b)
        except (ValueError, TypeError):
            pass
    raise TypeError(f'Expected an int-like value or pair, got {x!r}')

