import numpy as np
from scipy.spatial import Delaunay, QhullError
from ._fes import _FES
from .func import FITTING_TAGS
from .func.bspline import BSpline
from .constants import K_B, PRESSURE_CONVERSION
from .misc import broadcast_and_flatten, geom_mean
from .delta_free_energy_surface import _sq_sum


class GibbsFreeEnergySurface:
    """Represents a Gibbs free energy surface `G(p, T)`. The fit is performed
    in terms of the dimensionless Gibbs free energy as a function of reduced
    pressure and reduced inverse temperature:
    ```
    x′  =  p / p₀ ,
    y   =  T₀ / T ,
    G(p, T)  =  kT g(x′, y) ,
    ```

    where `p₀`  and `T₀` are arbitrary reference pressures and temperatures
    respectively.

    This object constructs `G(p, T)` from a known `F(V, T)` through numerical
    inversion of the `p(V)` isotherms, which should be supplied from a
    FreeEnergySurface or DeltaFreeEnergySurface object.

    Parameters
    ----------
    fes : instance of FreeEnergySurface or DeltaFreeEnergySurface
        The equation of state `F(V, T)`, to derive `G(p, T)` from.
    p_min : float, optional
        Lower-bound pressure to construct `G(p, T)` on, in bar. Defaults to
        0.0.
    p_max : float, optional
        Upper-bound pressure to construct `G(p, T)` on, in bar. Defaults to
        1e+5.
    N_models : int, optional
        Number of internal models for bootstrapping estimation of flexible
        model uncertainties. Defaults to 200.
    N_testpoints : int, optional
        Resolution of testpoints to evaluate `fes` at, along each axis.
        Defaults to 300.

    Notes
    -----
    GibbsFreeEnergySurface includes a range of methods for calculating various
    thermodynamic observables; for example, the `volume(p, T)` method
    calculates the volumes corresponding to the given pressures `p` and
    temperatures `T`. These methods share certain behaviors:

    - Each method is accompanied by another corresponding method, with
    `_unc` appended to its name, which reports the associated uncertainty
    based on statistical bootstrapping of an ensemble of models; for example,
    `volume(p, T)` has `volume_unc(p, T)`.

    - Regardless of the input shape, the output is always returned as a 1D
    ndarray, corresponding to flattened copies of the input `p` and `T`. This
    includes when `p` and `T` are provided as single floating point numbers.

    - Input points lying outside of the region of validity will return NaN.
    """

    def __init__(
            self,
            fes: _FES = None,
            p_min: float = 0.0,
            p_max: float = 1e+5,
            N_models: int = 200,
            N_testpoints: int = 300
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
        if N_testpoints < 5:
            raise RuntimeError('N_testpoints must be at least 5')
        
        # Establish bounds of `fes` and generate test points in (V, T) space
        V_ref = fes._V_ref
        self._T_ref = fes._T_ref
        x_min, x_max = np.min(fes.f._xknots), np.max(fes.f._xknots)
        y_min, y_max = np.min(fes.f._yknots), np.max(fes.f._yknots)
        V_test, T_test = np.meshgrid(
            V_ref / np.linspace(x_min, x_max, N_testpoints),
            self._T_ref / np.linspace(y_min, y_max, N_testpoints),
        )
        V_test, T_test = V_test.ravel(), T_test.ravel()
        p_test = fes.pressure(V_test, T_test)

        # Remove invalid points and keep pressure within specified range
        idx = (p_test >= p_min) & (p_test <= p_max)
        if np.count_nonzero(idx) < 4:
            raise RuntimeError('Not enough valid pressure points found')
        V_test, T_test, p_test = V_test[idx], T_test[idx], p_test[idx]
        p_min = max(np.min(p_test), p_min)
        p_max = min(np.max(p_test), p_max)
        if p_min >= p_max:
            raise RuntimeError('Pressure range collapsed; bad FES provided')
        self._p_ref = float((p_min + p_max) / 2.0)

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
        idx = (((np.isfinite(p_test) & np.isfinite(G_test))
                & (np.isfinite(H_test) & np.isfinite(Cp_test)))
               & (np.isfinite(alpha_test) & (beta_test > 0.0)))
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

        # Set fixed knots
        target_knot_spacing = ((fes.f._xknots.max() - fes.f._xknots.min())
                               / (np.unique(fes.f._xknots).shape[0] - 1))
        x_min, x_max = np.min(x), np.max(x)
        l_end_knots = np.full(5, x_min - (1e-9 * (x_max - x_min)))
        r_end_knots = np.full(5, x_max + (1e-9 * (x_max - x_min)))
        N_interior_knots = round(3. * (x_max - x_min) / target_knot_spacing)
        if N_interior_knots <= 0:
            xknots = np.concat([l_end_knots, r_end_knots])
        else:
            q = np.arange(1, N_interior_knots + 1) / (N_interior_knots + 1)
            interior = np.unique(np.quantile(x, q))
            interior = interior[(interior > x_min) & (interior < x_max)]
            xknots = np.concat([l_end_knots, interior, r_end_knots])
        target_knot_spacing = ((fes.f._yknots.max() - fes.f._yknots.min())
                               / (np.unique(fes.f._yknots).shape[0] - 1))
        y_min, y_max = np.min(y), np.max(y)
        l_end_knots = np.full(5, y_min - (1e-9 * (y_max - y_min)))
        r_end_knots = np.full(5, y_max + (1e-9 * (y_max - y_min)))
        N_interior_knots = round(3. * (y_max - y_min) / target_knot_spacing)
        if N_interior_knots <= 0:
            yknots = np.concat([l_end_knots, r_end_knots])
        else:
            q = np.arange(1, N_interior_knots + 1) / (N_interior_knots + 1)
            interior = np.unique(np.quantile(y, q))
            interior = interior[(interior > y_min) & (interior < y_max)]
            yknots = np.concat([l_end_knots, interior, r_end_knots])

        # Fit model
        g, g_err = (G - self._H_offset) / (K_B * T), G_err / (K_B * T)
        xdgdx = p * V / (PRESSURE_CONVERSION * K_B * T)
        xdgdx_err = p * V_err / (PRESSURE_CONVERSION * K_B * T)
        ydgdy = (H - self._H_offset) / (K_B * T)
        ydgdy_err = H_err / (K_B * T)
        x2ddfdxx = -beta * (p**2) * V / (PRESSURE_CONVERSION * K_B * T)
        x2ddfdxx_err = (_sq_sum(beta_err * V, beta * V_err) * (p**2)
                        / (PRESSURE_CONVERSION * K_B * T))
        y2ddfdyy, y2ddfdyy_err = -Cp / K_B, Cp_err / K_B
        xdfdxmxyddfdxy = alpha * p * V / (PRESSURE_CONVERSION * K_B)
        xdfdxmxyddfdxy_err = (_sq_sum(alpha_err * V, alpha * V_err) * p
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

        self._N_models = int(N_models)
        self._unc_multiplier = 1.0
        if self._N_models > 0:
            self._committee = self.g.get_bootstrap_committee(
                np.random.default_rng(82901), self._N_models
            )
            a = geom_mean(V_err / self.volume_unc(p, T))
            b = geom_mean(Cp_err / self.isobaric_heat_capacity_unc(p, T))
            c = geom_mean(alpha_err / self.thermal_expansion_coefficient_unc(p, T))
            d = geom_mean(beta_err / self.compressibility_unc(p, T))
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
    
    
