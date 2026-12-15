"""
Numba-compiled kernels for B-spline evaluation.

Each B-spline basis function of order `p` has local support, so at any given
point `x` only `p + 1` of them are nonzero: specifically, those with indices
`s - p, s - p + 1, ..., s`, where `s` is the index of the knot span containing
`x`. The overall computation of the full B-spline is thus accelerated by
evaluating only the nonzero basis functions sparsely.
"""

import numpy as np
from numba import jit


@jit(cache=True)
def _fill_window(x, knots, p, n_levels, out):
    """Evaluates the nonzero B-spline basis functions of order `p` and lower,
    at a given point `x`.

    Parameters
    ----------
    x : float
        Point to evaluate the B-spline basis functions at.
    knots : array_like of floats of shape (m,)
        Knot sequence defining the B-spline basis functions.
    p : int
        Highest B-spline order.
    n_levels : int
        Number of levels `d` below the order `p` to evaluate.
    out : ndarray of shape (n_levels, p + 1)
        A location into which the result is stored. On completion, `out[d,j]`
        contains the value of `Bᵢ⁽ᵖ⁻ᵈ⁾(x)`, where the basis function index `i
        = s - p + j` is decided by the knot index `s` which `x` falls within.
        These values are useful for e.g. evaluating the d-th derivative of the
        B-spline at `x`.

    Returns
    -------
    first : int
        The first basis function index `s - p`.
    """
    m = knots.shape[0]
    if not (knots[0] <= x <= knots[m-1]):
        out[:,:] = np.nan
        return 0
    s = np.searchsorted(knots, x, side='right') - 1
    out[:,:] = 0.0
    if s >= (m - 1):
        return 0

    w = np.zeros(p + 1)
    w[p] = 1.0
    if p < n_levels:
        out[p,:] = w
    for k in range(1, p + 1):
        # Build order-k functions in-place from the order-(k-1) ones
        for j in range(p - k, p + 1):
            i = s - p + j
            val = 0.0
            if 0 <= i <= (m - k - 2):
                d_left = knots[i+k] - knots[i]
                if d_left > 0.0:
                    val += (x - knots[i]) * w[j] / d_left
                if j < p:
                    d_right = knots[i+k+1] - knots[i+1]
                    if d_right > 0.0:
                        val += (knots[i+k+1] - x) * w[j+1] / d_right
            w[j] = val
        if p - k < n_levels:
            out[p-k,:] = w
    return s - p


@jit(cache=True)
def basis_windows(x, knots, p, n_levels):
    """Evaluates the nonzero B-spline basis functions of order `p` and lower,
    at a sequence of points `x`.

    Parameters
    ----------
    x : array_like of floats of shape (N,)
        Points to evaluate the B-spline basis functions at.
    knots : array_like of floats of shape (m,)
        Knot sequence defining the B-spline basis functions.
    p : int
        Highest B-spline order.
    n_levels : int
        Number of levels `d` below the order `p` to evaluate.

    Returns
    -------
    first : ndarray of ints of shape (N,)
        `first[n]` is the index of the first nonzero order-`p` basis function
        at each `x[n]`.
    vals : ndarray of floats of shape (n_levels, N, p + 1)
        `vals[d,n,j]` is the value of `Bᵢ⁽ᵖ⁻ᵈ⁾(x[n])`, where `i = first[n] +
        j`.
    """
    N = x.shape[0]
    first = np.empty(N, dtype=np.int64)
    vals = np.empty((n_levels, N, p + 1))
    buf = np.empty((n_levels, p + 1))
    for n in range(N):
        first[n] = _fill_window(x[n], knots, p, n_levels, buf)
        vals[:,n,:] = buf
    return first, vals


@jit(cache=True)
def basis_dense(x, knots, p):
    """Evaluates the full table of B-spline basis functions of order `p`, at a
    sequence of points `x`.

    Parameters
    ----------
    x : array_like of floats of shape (N,)
        Points to evaluate the B-spline basis functions at.
    knots : array_like of floats of shape (m,)
        Knot sequence defining the B-spline basis functions.
    p : int
        B-spline order.

    Returns
    -------
    vals : ndarray of floats of shape (m - p - 1, N)
        `vals[i,n]` is the value of `Bᵢ⁽ᵖ⁾(x[n])`.
    """
    n_basis = knots.shape[0] - p - 1
    first, vals = basis_windows(x, knots, p, 1)
    B = np.zeros((n_basis, x.shape[0]))
    for n in range(x.shape[0]):
        if np.isnan(vals[0,n,0]):
            B[:,n] = np.nan
            continue
        for a in range(p + 1):
            i = first[n] + a
            if 0 <= i < n_basis:
                B[i,n] = vals[0,n,a]
    return B


@jit(cache=True)
def eval_tensor_spline(x, y, xknots, yknots, px, py, deriv_orders, coeffs):
    """Evaluates the partial derivatives of a collection of `M` many 2D
    tensor-product B-splines at the sequence of points `(x, y)`, where all
    B-splines share the same knots and orders.

    Parameters
    ----------
    x, y : array_likes of shape (N,)
        x- and y-coordinates to evaluate the B-spline at.
    xknots, yknots : array_likes of floats of shape (mx,) and (my,)
        Knot sequences along the x- and y-coordinates respectively.
    px, py : ints
        B-spline orders along the x- and y-coordinates respectively.
    deriv_orders : array_like of ints of shape (K, 2)
        Each row `(dx, dy)` requests the evaluation of the partial derivative
        `∂ᵈˣ/∂xᵈˣ ∂ᵈʸ/∂yᵈʸ`.
    coeffs : array_like of floats of shape (K, nx', ny', M)
        The coefficients of the differentiated spline (as an order `(px-dx,
        py-dy)` spline) for each requested partial derivative order `k`, for
        each of the `M` members of the collection of B-splines.

    Returns
    -------
    out : ndarray of floats of shape (K, N, M)
        The k-th entry contains the requested partial derivative `∂ᵈˣ/∂xᵈˣ
        ∂ᵈʸ/∂yᵈʸ`, evaluated at the `N` many points `(x, y)`, for the `M` many
        B-splines. Entries where the requested order exceeds the spline order
        will be masked by zeroes.
    """
    N = x.shape[0]
    K, nxc, nyc, M = coeffs.shape
    n_lx = min(np.max(deriv_orders[:,0]), px) + 1
    n_ly = min(np.max(deriv_orders[:,1]), py) + 1
    fx, bx = basis_windows(x, xknots, px, n_lx)
    fy, by = basis_windows(y, yknots, py, n_ly)
    out = np.zeros((K,N,M))
    for n in range(N):
        for k in range(K):
            dx, dy = deriv_orders[k,0], deriv_orders[k,1]
            if dx > px or dy > py:
                continue
            for a in range(px + 1):
                i = fx[n] + a
                if i < 0 or i >= nxc:
                    continue
                for b in range(py + 1):
                    j = fy[n] + b
                    if j < 0 or j >= nyc:
                        continue
                    w = bx[dx,n,a] * by[dy,n,b]
                    for m in range(M):
                        out[k,n,m] += w * coeffs[k,i,j,m]
    return out