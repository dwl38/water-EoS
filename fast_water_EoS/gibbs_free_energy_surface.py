import numpy as np
from scipy.spatial import Delaunay, QhullError
from ._fes import _FES
from .func import FITTING_TAGS
from .func.bspline import BSpline
from .constants import K_B, PRESSURE_CONVERSION
from .misc import broadcast_and_flatten, geom_mean
from .delta_free_energy_surface import _sq_sum


_X_REFINEMENT = 6
_Y_REFINEMENT = 3
_POINTS_PER_INTERVAL = 15


def _subdivide(breaks, n):
    """Split each interval of the sorted array `breaks` into `n` equal parts."""
    fractions = np.arange(n) / n
    inner = breaks[:-1,None] + (np.diff(breaks)[:,None] * fractions[None,:])
    return np.append(inner.ravel(), breaks[-1])


def _merge_slivers(breaks):
    """Remove the interior breakpoint next to either end of `breaks`, if the
    end interval is much narrower than its neighbor."""
    if len(breaks) > 2:
        if (breaks[1] - breaks[0]) < (0.5 * (breaks[2] - breaks[1])):
            breaks = np.delete(breaks, 1)
        if (breaks[-1] - breaks[-2]) < (0.5 * (breaks[-2] - breaks[-3])):
            breaks = np.delete(breaks, -2)
    return breaks


class _SourceDomain:
    """Region of validity of a source `F(V, T)` in its own reduced coordinates
    `x = V₀/V`, `y = T₀/T`."""

    def __init__(self, fes: _FES):
        xknots = getattr(fes.f, '_xknots', None)
        yknots = getattr(fes.f, '_yknots', None)
        if (xknots is None) or (yknots is None):
            raise RuntimeError('`fes` must be a fitted B-spline model')
        self.fes = fes
        self.xbreaks = np.unique(xknots)
        self.ybreaks = np.unique(yknots)

        # Half-planes `n·(x, y) + c <= 0` bounding the region
        eqns = fes._convex_hull_eqns
        if eqns is None:
            eqns = np.asarray([
                [-1.0, 0.0, self.xbreaks[0]], [1.0, 0.0, -self.xbreaks[-1]],
                [0.0, -1.0, self.ybreaks[0]], [0.0, 1.0, -self.ybreaks[-1]],
            ])
        self.eqns = eqns

        # Vertices of the region, from pairwise intersections of its edges
        i, j = np.triu_indices(eqns.shape[0], k=1)
        det = (eqns[i,0] * eqns[j,1]) - (eqns[j,0] * eqns[i,1])
        keep = np.abs(det) > 1e-12
        i, j, det = i[keep], j[keep], det[keep]
        x = ((eqns[i,1] * eqns[j,2]) - (eqns[j,1] * eqns[i,2])) / det
        y = ((eqns[j,0] * eqns[i,2]) - (eqns[i,0] * eqns[j,2])) / det
        dist = (np.column_stack([x, y]) @ eqns[:,:2].T) + eqns[:,2]
        self.vertex_y = np.unique(y[np.all(dist < 1e-9, axis=1)])
        inset = 1e-10 * (self.vertex_y[-1] - self.vertex_y[0])
        self.y_min = self.vertex_y[0] + inset
        self.y_max = self.vertex_y[-1] - inset


    def x_interval(self, y):
        """Lower and upper bounds of `x` inside the region, at a given `y`."""
        a, b, c = self.eqns.T
        with np.errstate(divide='ignore', invalid='ignore'):
            bound = -((b * y) + c) / a
        lo = np.max(bound[a < -1e-12], initial=self.xbreaks[0])
        hi = np.min(bound[a > 1e-12], initial=self.xbreaks[-1])
        inset = 1e-10 * max(hi - lo, 0.0)
        return lo + inset, hi - inset


    def pressure(self, x, y):
        return self.fes.pressure(self.fes._V_ref / x, self.fes._T_ref / y)


    def isotherms(self, ys, xbreaks):
        """Returns a list of `(y, x, p)` for each `y` in `ys`, where `x` spans
        the region and includes the values of `xbreaks` lying inside it, and
        `p` is the running maximum of the pressure."""
        rows = []
        for y in ys:
            lo, hi = self.x_interval(y)
            if lo < hi:
                inner = xbreaks[(xbreaks > lo) & (xbreaks < hi)]
                rows.append((y, np.concat([[lo], inner, [hi]])))
        sizes = [x.size for _, x in rows]
        p = self.pressure(
            np.concat([x for _, x in rows]),
            np.repeat([y for y, _ in rows], sizes),
        )
        result = []
        for (y, x), p_row in zip(rows, np.split(p, np.cumsum(sizes)[:-1])):
            valid = np.isfinite(p_row)
            if np.count_nonzero(valid) > 1:
                p_mono = np.maximum.accumulate(p_row[valid])
                result.append((y, x[valid], p_mono))
        return result


    def solve_x(self, y, p_target, x_lo, x_hi, iterations=30):
        """Vectorized bisection for `p(x, y) = p_target`, given brackets."""
        for _ in range(iterations):
            x_mid = 0.5 * (x_lo + x_hi)
            below = self.pressure(x_mid, y) < p_target
            x_lo = np.where(below, x_mid, x_lo)
            x_hi = np.where(below, x_hi, x_mid)
        return 0.5 * (x_lo + x_hi)


def _find_bounds(domain, table, p_min, p_max):
    """Pressure and inverse temperature bounds of the region of the source
    model lying within `[p_min, p_max]`."""
    p_lo = max(min(p[0] for _, _, p in table), p_min)
    p_hi = min(max(p[-1] for _, _, p in table), p_max)
    if p_lo >= p_hi:
        raise RuntimeError('Pressure range collapsed; bad FES provided')

    def overlaps(row):
        return (row[2][-1] >= p_lo) and (row[2][0] <= p_hi)

    valid = [k for k, row in enumerate(table) if overlaps(row)]
    if not valid:
        raise RuntimeError('Not enough valid pressure points found')

    def sharpen(inside, outside):
        y_in, y_out = table[inside][0], table[outside][0]
        for _ in range(20):
            y_mid = 0.5 * (y_in + y_out)
            rows = domain.isotherms([y_mid], domain.xbreaks)
            if rows and overlaps(rows[0]):
                y_in = y_mid
            else:
                y_out = y_mid
        return y_in

    first, last = valid[0], valid[-1]
    y_lo = sharpen(first, first - 1) if first > 0 else table[first][0]
    y_hi = (sharpen(last, last + 1) if last < (len(table) - 1)
            else table[last][0])
    return float(p_lo), float(p_hi), y_lo, y_hi


def _find_breaks(domain, table, p_lo, p_hi, y_lo, y_hi, p_ref):
    """Distinct knot positions (including both ends) for `G`, along the
    `x′ = p/p₀` and `y = T₀/T` axes."""

    # y is shared with the source model, so simply refine its knots
    inner = domain.ybreaks[(domain.ybreaks > y_lo) & (domain.ybreaks < y_hi)]
    breaks = _merge_slivers(np.concat([[y_lo], inner, [y_hi]]))
    ybreaks = _subdivide(breaks, _Y_REFINEMENT)

    # x′ is obtained by mapping the refined source knots onto pressures
    refined = _subdivide(domain.xbreaks, _X_REFINEMENT)
    index = np.arange(domain.xbreaks.size, dtype=float)
    pool, span = [], 0.0
    for _, x, p in table:
        if (p[-1] < p_lo) or (p[0] > p_hi):
            continue
        ends = np.interp([p_lo, p_hi], p, x)
        span = max(span, np.diff(np.interp(ends, domain.xbreaks, index))[0])
        p_row = p[np.isin(x, refined)]
        pool.append(p_row[(p_row > p_lo) & (p_row < p_hi)])
    pool = np.concat(pool) / p_ref
    N_intervals = max(round(_X_REFINEMENT * span), 1)
    q = np.arange(1, N_intervals) / N_intervals
    inner = np.unique(np.quantile(pool, q)) if pool.size else pool
    xbreaks = np.concat([[p_lo / p_ref], inner, [p_hi / p_ref]])
    return _merge_slivers(xbreaks), ybreaks


def _find_testpoints(domain, xbreaks, ybreaks, p_lo, p_hi, p_ref):
    """Source coordinates `(x, y)` of test points, distributed evenly over the
    knot intervals of `G`."""
    fine = _subdivide(domain.xbreaks, _X_REFINEMENT * _POINTS_PER_INTERVAL)
    targets = _subdivide(xbreaks, _POINTS_PER_INTERVAL) * p_ref
    inset = 1e-9 * (p_hi - p_lo)
    p_lo, p_hi = p_lo + inset, p_hi - inset
    x_all, y_all, ends = [], [], []
    ys = _subdivide(ybreaks, _POINTS_PER_INTERVAL)
    for y, x, p in domain.isotherms(ys, fine):
        a, b = max(p_lo, p[0]), min(p_hi, p[-1])
        if a > b:
            continue
        inner = targets[(targets > a) & (targets < b)]
        x_row = np.concat([[x[0]], np.interp(inner, p, x), [x[-1]]])
        if p[0] < p_lo:
            k = np.clip(np.searchsorted(p, p_lo), 1, p.size - 1)
            index = sum(row.size for row in x_all)
            ends.append((index, y, p_lo, x[k-1], x[k]))
        if p[-1] > p_hi:
            k = np.clip(np.searchsorted(p, p_hi), 1, p.size - 1)
            index = sum(row.size for row in x_all) + x_row.size - 1
            ends.append((index, y, p_hi, x[k-1], x[k]))
        x_all.append(x_row)
        y_all.append(np.full_like(x_row, y))
    if not x_all:
        raise RuntimeError('Not enough valid pressure points found')
    x, y = np.concat(x_all), np.concat(y_all)
    if ends:
        index, y_end, target, x_lo, x_hi = map(np.asarray, zip(*ends))
        x[index] = domain.solve_x(y_end, target, x_lo, x_hi)
    points = np.unique(np.column_stack([x, y]), axis=0)
    return points[:,0], points[:,1]


def _make_knots(breaks, values):
    lo, hi = np.min(values), np.max(values)
    pad = 1e-9 * (hi - lo)
    interior = breaks[(breaks > lo) & (breaks < hi)]
    return np.concat([np.full(5, lo - pad), interior, np.full(5, hi + pad)])


class GibbsFreeEnergySurface:

    def __init__(
            self,
            fes: _FES = None,
            p_min: float = 0.0,
            p_max: float = 1e+5,
            N_models: int = 200,
        ):

        if fes is None:
            self._p_ref = 1.0
            self._T_ref = 300.0
            self._N_models = 0
            self._H_offset = 0.0
            self._unc_multiplier = 1.0
            self._convex_hull_eqns = None
            self.g = None
            return
        
        if p_min >= p_max:
            raise RuntimeError('p_min must be smaller than p_max!')

        # Establish bounds from `fes`, then knots, then test points
        domain = _SourceDomain(fes)
        self._T_ref = fes._T_ref
        table_y = np.unique(np.concat([
            _subdivide(domain.ybreaks, _Y_REFINEMENT), domain.vertex_y,
        ]).clip(domain.y_min, domain.y_max))
        table = domain.isotherms(table_y, _subdivide(
            domain.xbreaks, _X_REFINEMENT * _POINTS_PER_INTERVAL,
        ))
        p_lo, p_hi, y_lo, y_hi = _find_bounds(domain, table, p_min, p_max)
        self._p_ref = (p_lo + p_hi) / 2.0
        xbreaks, ybreaks = _find_breaks(
            domain, table, p_lo, p_hi, y_lo, y_hi, self._p_ref,
        )
        x_test, y_test = _find_testpoints(
            domain, xbreaks, ybreaks, p_lo, p_hi, self._p_ref,
        )
        V_test, T_test = fes._V_ref / x_test, self._T_ref / y_test

        # Calculate points to fit to
        p_test = fes.pressure(V_test, T_test)
        p_test_err = fes.pressure_unc(V_test, T_test)
        G_test = fes.gibbs_free_energy(V_test, T_test)
        G_test_err = fes.gibbs_free_energy_unc(V_test, T_test)
        H_test = fes.enthalpy(V_test, T_test)
        H_test_err = fes.enthalpy_unc(V_test, T_test)
        Cp_test = fes.isobaric_heat_capacity(V_test, T_test)
        Cp_test_err = fes.isobaric_heat_capacity_unc(V_test, T_test)
        alpha_test = fes.thermal_expansion_coefficient(V_test, T_test)
        alpha_test_err = fes.thermal_expansion_coefficient_unc(V_test, T_test)
        beta_test = fes.compressibility(V_test, T_test)
        beta_test_err = fes.compressibility_unc(V_test, T_test)
        p_tol = 1e-9 * (p_hi - p_lo)
        idx = (((np.isfinite(p_test) & np.isfinite(G_test))
                & (np.isfinite(H_test) & np.isfinite(Cp_test)))
               & ((np.isfinite(alpha_test) & (beta_test > 0.0))
                  & ((p_test >= p_lo - p_tol) & (p_test <= p_hi + p_tol))))
        if np.count_nonzero(idx) < 4:
            raise RuntimeError('Not enough valid pressure points found')
        V, T = V_test[idx], T_test[idx]
        p, p_err = p_test[idx], p_test_err[idx]
        G, G_err = G_test[idx], G_test_err[idx]
        H, H_err = H_test[idx], H_test_err[idx]
        Cp, Cp_err = Cp_test[idx], Cp_test_err[idx]
        alpha, alpha_err = alpha_test[idx], alpha_test_err[idx]
        beta, beta_err = beta_test[idx], beta_test_err[idx]
        V_err = V * beta * p_err
        G_err = _sq_sum(G_err, V * p_err / PRESSURE_CONVERSION)
        H_err = _sq_sum(H_err, V * p_err / PRESSURE_CONVERSION)
        x = p / self._p_ref
        y = self._T_ref / T
        try:
            points = np.column_stack([x, y])
            triangulation = Delaunay(points)
            s = triangulation.simplices
            p0, p1, p2 = points[s[:,0]], points[s[:,1]], points[s[:,2]]
            areas = 0.5 * np.abs(
                (((p1[:,0] - p0[:,0]) * (p2[:,1] - p0[:,1]))
                 - ((p2[:,0] - p0[:,0]) * (p1[:,1] - p0[:,1]))),
            )
            weights = np.zeros(points.shape[0], dtype=float)
            for k in range(3):
                np.add.at(weights, s[:,k], areas / 3.0)
            self._H_offset = float(np.dot(weights, H) / np.sum(weights))
            edges = Delaunay(points).convex_hull
            edge_vec = points[edges[:,1]] - points[edges[:,0]]
            normals = np.column_stack([edge_vec[:,1], -edge_vec[:,0]])
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            offsets = -np.einsum('ij,ij->i', normals, points[edges[:,0]])
            edge_CoM = np.mean(points[np.unique(edges)], axis=0)
            sign_flip = (((normals @ edge_CoM) + offsets) > 0)
            normals[sign_flip] *= -1
            offsets[sign_flip] *= -1
            self._convex_hull_eqns = np.column_stack([normals, offsets])
        except QhullError:
            self._H_offset = float(np.nanmean(H))
            self._convex_hull_eqns = None

        xknots, yknots = _make_knots(xbreaks, x), _make_knots(ybreaks, y)

        # Fit model
        g, g_err = (G - self._H_offset) / (K_B * T), G_err / (K_B * T)
        xdgdx = p * V / (PRESSURE_CONVERSION * K_B * T)
        xdgdx_err = np.abs(p) * V_err / (PRESSURE_CONVERSION * K_B * T)
        ydgdy = (H - self._H_offset) / (K_B * T)
        ydgdy_err = H_err / (K_B * T)
        x2ddfdxx = -beta * (p**2) * V / (PRESSURE_CONVERSION * K_B * T)
        x2ddfdxx_err = (_sq_sum(beta_err * V, beta * V_err) * (p**2)
                        / (PRESSURE_CONVERSION * K_B * T))
        y2ddfdyy, y2ddfdyy_err = -Cp / K_B, Cp_err / K_B
        xdfdxmxyddfdxy = alpha * p * V / (PRESSURE_CONVERSION * K_B)
        xdfdxmxyddfdxy_err = (_sq_sum(alpha_err * V, alpha * V_err) * np.abs(p)
                              / (PRESSURE_CONVERSION * K_B))
        N_points = x.shape[0]
        self.g = BSpline(reg_orders=-1, knots=(xknots, yknots))
        self.g.fit(
            np.concat([x, x, x, x, x, x], axis=0),
            np.concat([y, y, y, y, y, y], axis=0),
            np.concat([g, xdgdx, ydgdy, x2ddfdxx, y2ddfdyy,
                       xdfdxmxyddfdxy], axis=0),
            np.concat([g_err, xdgdx_err, ydgdy_err, x2ddfdxx_err,
                       y2ddfdyy_err, xdfdxmxyddfdxy_err], axis=0),
            (([FITTING_TAGS['f'],] * N_points)
             + ([FITTING_TAGS['xdfdx'],] * N_points)
             + ([FITTING_TAGS['ydfdy'],] * N_points)
             + ([FITTING_TAGS['x2ddfdxx'],] * N_points)
             + ([FITTING_TAGS['y2ddfdyy'],] * N_points)
             + ([FITTING_TAGS['xdfdx-xyddfdxy'],] * N_points)),
        )

        print(f'Fitted on {N_points} points')

        self._N_models = int(N_models)
        self._unc_multiplier = 1.0
        if self._N_models > 0:
            self._committee = self.g.get_bootstrap_committee(
                np.random.default_rng(82901), self._N_models
            )
            def _unc_ratio(obs_err, pred_err) -> float:
                unc_ratios = obs_err / pred_err(p, T)
                idx = np.isfinite(unc_ratios)
                if np.count_nonzero(idx) < 4:
                    return 1.0
                return geom_mean(unc_ratios[idx])
            a = _unc_ratio(V_err, self.volume_unc)
            b = _unc_ratio(Cp_err, self.isobaric_heat_capacity_unc)
            c = _unc_ratio(alpha_err, self.thermal_expansion_coefficient_unc)
            d = _unc_ratio(beta_err, self.compressibility_unc)
            self._unc_multiplier = max(geom_mean([a, b, c, d]), 1.0)
        else:
            self._committee = None


    def get_params(self, prefix=''):
        params = {
            prefix + 'object_type': 'GibbsFreeEnergySurface',
            prefix + 'N_models': int(self._N_models),
            prefix + 'p_ref': float(self._p_ref),
            prefix + 'T_ref': float(self._T_ref),
            prefix + 'H_offset': float(self._H_offset),
            prefix + 'unc_multiplier': float(self._unc_multiplier),
        }
        if self._convex_hull_eqns is not None:
            params[prefix + 'convex_hull_eqns'] = self._convex_hull_eqns
        params.update(self.g.get_params(prefix + 'g_'))
        return params
    

    def load_params(self, params, prefix=''):
        self._N_models = int(params[prefix + 'N_models'])
        self._p_ref = float(params[prefix + 'p_ref'])
        self._T_ref = float(params[prefix + 'T_ref'])
        self._H_offset = float(params[prefix + 'H_offset'])
        self._unc_multiplier = float(params[prefix + 'unc_multiplier'])
        if (prefix + 'convex_hull_eqns') in params:
            self._convex_hull_eqns = params[prefix + 'convex_hull_eqns']
        else:
            self._convex_hull_eqns = None
        self.g = BSpline()
        self.g.load_params(params, prefix + 'g_')
        if self._N_models > 0:
            self._committee = self.g.get_bootstrap_committee(
                np.random.default_rng(82901), self._N_models,
            )
        else:
            self._committee = None


    def load_from_file(self, file):
        loaded = np.load(file)
        if 'object_type' not in loaded:
            raise IOError('Invalid file!')
        elif loaded['object_type'] != 'GibbsFreeEnergySurface':
            raise IOError('Wrong file type!')
        self.load_params(loaded)
        loaded.close()


    def save_to_file(self, file):
        np.savez_compressed(file, **self.get_params())


    def _mask_and_cast_to_xy(self, p, T):
        p, T = broadcast_and_flatten(p, T)
        x, y = p / self._p_ref, self._T_ref / T
        if self._convex_hull_eqns is None:
            return np.full_like(x, True), x, y, p, T
        points = np.column_stack([x, y])
        signed_dist = ((points @ self._convex_hull_eqns[:,:-1].T)
                       + self._convex_hull_eqns[:,-1])
        return np.all(signed_dist < 1.0e-12, axis=1), x, y, p, T


    def _committee_unc(self, x, y, derivs, func):
        if self._committee is None:
            return np.zeros_like(x)
        return self._unc_multiplier * self._committee.std(x, y, derivs, func)


    def free_energy(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        g, dgdx = self.g.eval_derivs(x, y, [(0, 0), (1, 0)])
        result = (K_B * T * (g - (x * dgdx))) + self._H_offset
        return np.where(mask, result, np.nan)


    def free_energy_unc(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        stdev = self._committee_unc(
            x, y, [(0, 0), (1, 0)], lambda x, y, g, dgdx: g - (x * dgdx),
        )
        result = K_B * T * stdev
        return np.where(mask, np.abs(result), np.nan)
        

    def internal_energy(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        dgdx, dgdy = self.g.eval_derivs(x, y, [(1, 0), (0, 1)])
        result = (K_B * T * ((y * dgdy) - (x * dgdx))) + self._H_offset
        return np.where(mask, result, np.nan)
        

    def internal_energy_unc(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        def func(x, y, dgdx, dgdy):
            return (y * dgdy) - (x * dgdx)
        stdev = self._committee_unc(x, y, [(1, 0), (0, 1)], func)
        result = K_B * T * stdev
        return np.where(mask, np.abs(result), np.nan)
        

    def enthalpy(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        result = (K_B * T * y * self.g.dfdy(x, y)) + self._H_offset
        return np.where(mask, result, np.nan)
        

    def enthalpy_unc(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        stdev = self._committee_unc(x, y, [(0, 1),], lambda x, y, dgdy: dgdy)
        result = K_B * T * y * stdev
        return np.where(mask, np.abs(result), np.nan)


    def gibbs_free_energy(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        result = (K_B * T * self.g.f(x, y)) + self._H_offset
        return np.where(mask, result, np.nan)


    def gibbs_free_energy_unc(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        stdev = self._committee_unc(x, y, [(0, 0),], lambda x, y, g: g)
        result = K_B * T * stdev
        return np.where(mask, np.abs(result), np.nan)


    def entropy(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        g, dgdy = self.g.eval_derivs(x, y, [(0, 0), (0, 1)])
        result = K_B * ((y * dgdy) - g)
        return np.where(mask, result, np.nan)


    def entropy_unc(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        stdev = self._committee_unc(
            x, y, [(0, 0), (0, 1)], lambda x, y, g, dgdy: (y * dgdy) - g,
        )
        result = K_B * stdev
        return np.where(mask, np.abs(result), np.nan)
    

    def volume(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        result = PRESSURE_CONVERSION * K_B * T * x * self.g.dfdx(x, y) / p
        return np.where(mask, result, np.nan)


    def volume_unc(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        stdev = self._committee_unc(x, y, [(1, 0),], lambda x, y, dgdx: dgdx)
        result = PRESSURE_CONVERSION * K_B * T * x * stdev / p
        return np.where(mask, np.abs(result), np.nan)


    def heat_capacity(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        vals = self.g.eval_derivs(x, y, [(1, 0), (2, 0), (1, 1), (0, 2)])
        dgdx, ddgdxx, ddgdxy, ddgdyy = vals
        numer = dgdx - (y * ddgdxy)
        result = K_B * (((numer**2) / ddgdxx) - ((y**2) * ddgdyy))
        return np.where(mask, result, np.nan)


    def heat_capacity_unc(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        def func(x, y, dgdx, ddgdxx, ddgdxy, ddgdyy):
            return ((((dgdx - (y * ddgdxy))**2) / ddgdxx)
                    - ((y**2) * ddgdyy))
        stdev = self._committee_unc(
            x, y, [(1, 0), (2, 0), (1, 1), (0, 2)], func,
        )
        result = K_B * stdev
        return np.where(mask, np.abs(result), np.nan)
    

    def compressibility(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        dgdx, ddgdxx = self.g.eval_derivs(x, y, [(1, 0), (2, 0)])
        result = -x * ddgdxx / (dgdx * p)
        return np.where(mask, result, np.nan)


    def compressibility_unc(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        def func(x, y, dgdx, ddgdxx):
            return x * ddgdxx / dgdx
        stdev = self._committee_unc(x, y, [(1, 0), (2, 0)], func)
        result = stdev / p
        return np.where(mask, np.abs(result), np.nan)


    def thermal_pressure_coefficient(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        vals = self.g.eval_derivs(x, y, [(1, 0), (2, 0), (1, 1)])
        dgdx, ddgdxx, ddgdxy = vals
        result = p * (y * ddgdxy - dgdx) / (x * ddgdxx * T)
        return np.where(mask, result, np.nan)


    def thermal_pressure_coefficient_unc(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        def func(x, y, dgdx, ddgdxx, ddgdxy):
            return ((y * ddgdxy) - dgdx) / (x * ddgdxx)
        stdev = self._committee_unc(x, y, [(1, 0), (2, 0), (1, 1)], func)
        result = p * stdev / T
        return np.where(mask, np.abs(result), np.nan)


    def thermal_expansion_coefficient(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        dgdx, ddgdxy = self.g.eval_derivs(x, y, [(1, 0), (1, 1)])
        result = (1. - (y * ddgdxy / dgdx)) / T
        return np.where(mask, result, np.nan)


    def thermal_expansion_coefficient_unc(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        def func(x, y, dgdx, ddgdxy):
            return y * ddgdxy / dgdx
        stdev = self._committee_unc(x, y, [(1, 0), (1, 1)], func)
        result = stdev / T
        return np.where(mask, np.abs(result), np.nan)


    def isobaric_heat_capacity(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        result = -K_B * (y**2) * self.g.ddfdyy(x, y)
        return np.where(mask, result, np.nan)


    def isobaric_heat_capacity_unc(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        stdev = self._committee_unc(x, y, [(0, 2),],
                                    lambda x, y, ddgdyy: ddgdyy)
        result = K_B * (y**2) * stdev
        return np.where(mask, np.abs(result), np.nan)
    

    def isothermal_bulk_modulus(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        dgdx, ddgdxx = self.g.eval_derivs(x, y, [(1, 0), (2, 0)])
        result = -p * dgdx / (x * ddgdxx)
        return np.where(mask, result, np.nan)


    def isothermal_bulk_modulus_unc(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        def func(x, y, dgdx, ddgdxx):
            return dgdx / (x * ddgdxx)
        stdev = self._committee_unc(x, y, [(1, 0), (2, 0)], func)
        result = p * stdev
        return np.where(mask, np.abs(result), np.nan)
    

    def isentropic_bulk_modulus(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        vals = self.g.eval_derivs(x, y, [(1, 0), (2, 0), (1, 1), (0, 2)])
        dgdx, ddgdxx, ddgdxy, ddgdyy = vals
        numer = (y**2) * dgdx * ddgdyy
        part1 = x * ((dgdx - (y * ddgdxy))**2)
        part2 = x * (y**2) * ddgdxx * ddgdyy
        result = p * numer / (part1 - part2)
        return np.where(mask, result, np.nan)


    def isentropic_bulk_modulus_unc(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        def func(x, y, dgdx, ddgdxx, ddgdxy, ddgdyy):
            return (((y**2) * dgdx * ddgdyy)
                    / ((x * ((dgdx - (y * ddgdxy))**2))
                       - (x * (y**2) * ddgdxx * ddgdyy)))
        stdev = self._committee_unc(
            x, y, [(1, 0), (2, 0), (1, 1), (0, 2)], func,
        )
        result = p * stdev
        return np.where(mask, np.abs(result), np.nan)
    
    
