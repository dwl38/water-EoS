import numpy as np
from scipy.optimize import linprog
from scipy.spatial import Delaunay, QhullError
from ._fes import _FES
from .func import FITTING_TAGS
from .func.bspline import BSpline
from .constants import K_B, PRESSURE_CONVERSION
from .misc import broadcast_and_flatten


class GibbsFreeEnergySurface:
    """Represents a Gibbs free energy surface `G(p, T)`. The fit is performed
    in terms of the dimensionless Gibbs free energy as a function of reduced
    inverse pressure and reduced inverse temperature:
    ```
    x′  =  p₀ / p ,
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
        Lower-bound pressure to construct `G(p, T)` on, in bar; must be
        positive. Defaults to 1e-5.
    p_max : float, optional
        Upper-bound pressure to construct `G(p, T)` on, in bar. Defaults to
        1e+5.
    N_models : int, optional
        Number of internal models for bootstrapping estimation of flexible
        model uncertainties. Defaults to 200.
    N_testpoints : int, optional
        Resolution of testpoints to evaluate `fes` at, along each axis.
        Defaults to 200.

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

    def __init__(self, fes: _FES, p_min: float = 1e-5, p_max: float = 1e+5,
                 N_models: int = 200, N_testpoints: int = 200):
        
        if p_min <= 0.0:
            raise RuntimeError('p_min must be positive!')
        if p_min >= p_max:
            raise RuntimeError('p_min must be smaller than p_max!')
        if N_testpoints < 5:
            raise RuntimeError('N_testpoints must be at least 5')
        
        # Establish bounds of `fes` and generate test points in (V, T) space
        V_ref = fes._V_ref
        self._T_ref = fes._T_ref
        if fes._convex_hull_eqns is None:
            x_min, x_max = 0.01, 6.0
            y_min, y_max = 0.01, 6.0
        else:
            A_ub = fes._convex_hull_eqns[:,:-1]
            b_ub = -fes._convex_hull_eqns[:,-1]
            x_min = linprog([1, 0], A_ub, b_ub).fun
            x_max = -linprog([-1, 0], A_ub, b_ub).fun
            y_min = linprog([0, 1], A_ub, b_ub).fun
            y_max = -linprog([0, -1], A_ub, b_ub).fun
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
        self._p_ref = float(2.0 / ((1.0 / p_min) + (1.0 / p_max)))

        # Ensure there are enough points to use
        N_points = V_test.shape[0]
        N_target_points = (N_testpoints**2) // 2
        rng = np.random.default_rng(92837)
        while N_points < N_target_points:
            deficit = min(N_target_points - N_points, N_points // 2)
            idx = rng.choice(N_points, 2 * deficit, replace=False)
            idx_l, idx_r = idx[:deficit], idx[deficit:]
            new_V_test = 0.5 * (V_test[idx_l] + V_test[idx_r])
            new_T_test = 0.5 * (T_test[idx_l] + T_test[idx_r])
            new_p_test = fes.pressure(new_V_test, new_T_test)
            idx = (new_p_test >= p_min) & (new_p_test <= p_max)
            V_test = np.concat([V_test, new_V_test[idx]], axis=0)
            T_test = np.concat([T_test, new_T_test[idx]], axis=0)
            N_points = V_test.shape[0]

        # Calculate points to fit to
        p_test = fes.pressure(V_test, T_test)
        G_test = fes.gibbs_free_energy(V_test, T_test)
        G_test_err = fes.gibbs_free_energy_unc(V_test, T_test)
        idx = ((np.isfinite(p_test) & np.isfinite(G_test))
               & np.isfinite(G_test_err))
        x = self._p_ref / p_test[idx]
        y = self._T_ref / T_test[idx]
        g = G_test[idx] / (K_B * T_test[idx])
        g_err = G_test_err[idx] / (K_B * T_test[idx])

        try:
            points = np.column_stack([x, y])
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
            self._convex_hull_eqns = None

        self.g = BSpline()
        self.g.fit(x, y, g, g_err, FITTING_TAGS['f'])

        self._N_models = int(N_models)
        if self._N_models > 0:
            self._committee = self.g.get_bootstrap_committee(
                rng, self._N_models
            )
        else:
            self._committee = None


    def get_params(self, prefix=''):
        params = {
            prefix + 'object_type': 'GibbsFreeEnergySurface',
            prefix + 'N_models': int(self._N_models),
            prefix + 'p_ref': float(self._p_ref),
            prefix + 'T_ref': float(self._T_ref),
        }
        if self._convex_hull_eqns is not None:
            params[prefix + 'convex_hull_eqns'] = self._convex_hull_eqns
        params.update(self.g.get_params(prefix + 'g_'))
        return params
    

    def load_params(self, params, prefix=''):
        self._N_models = int(params[prefix + 'N_models'])
        self._p_ref = float(params[prefix + 'p_ref'])
        self._T_ref = float(params[prefix + 'T_ref'])
        if (prefix + 'convex_hull_eqns') in params:
            self._convex_hull_eqns = params[prefix + 'convex_hull_eqns']
        else:
            self._convex_hull_eqns = None
        self.g = BSpline()
        self.g.load_params(params, prefix + 'g_')
        if self._N_models > 0:
            self._committee = self.g.get_bootstrap_committee(
                np.random.default_rng(92837), self._N_models,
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
        x, y = self._p_ref / p, self._T_ref / T
        if self._convex_hull_eqns is None:
            return np.full_like(x, True), x, y, p, T
        points = np.column_stack([x, y])
        signed_dist = ((points @ self._convex_hull_eqns[:,:-1].T)
                       + self._convex_hull_eqns[:,-1])
        return np.all(signed_dist < 1.0e-12, axis=1), x, y, p, T


    def _committee_unc(self, x, y, derivs, func):
        if self._committee is None:
            return np.zeros_like(x)
        return self._committee.std(x, y, derivs, func)


    def free_energy(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        g, dgdx = self.g.eval_derivs(x, y, [(0, 0), (1, 0)])
        result = K_B * T * (g + (x * dgdx))
        return np.where(mask, result, np.nan)


    def free_energy_unc(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        stdev = self._committee_unc(
            x, y, [(0, 0), (1, 0)], lambda x, y, g, dgdx: g + (x * dgdx),
        )
        result = K_B * T * stdev
        return np.where(mask, np.abs(result), np.nan)
        

    def internal_energy(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        dgdx, dgdy = self.g.eval_derivs(x, y, [(1, 0), (0, 1)])
        result = K_B * T * ((x * dgdx) + (y * dgdy))
        return np.where(mask, result, np.nan)
        

    def internal_energy_unc(self, V, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        def func(x, y, dgdx, dgdy):
            return (x * dgdx) + (y * dgdy)
        stdev = self._committee_unc(x, y, [(1, 0), (0, 1)], func)
        result = K_B * T * y * stdev
        return np.where(mask, np.abs(result), np.nan)
        

    def enthalpy(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        result = K_B * T * y * self.g.dfdy(x, y)
        return np.where(mask, result, np.nan)
        

    def enthalpy_unc(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        stdev = self._committee_unc(x, y, [(0, 1),], lambda x, y, dgdy: dgdy)
        result = K_B * T * stdev
        return np.where(mask, np.abs(result), np.nan)


    def gibbs_free_energy(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        result = K_B * T * self.g.f(x, y)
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
        result = -PRESSURE_CONVERSION * K_B * T * x * self.g.dfdx(x, y) / p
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
        part1 = (y**2) * ddgdyy
        numer = dgdx - (y * ddgdxy)
        denom = (2. * dgdx) + (x * ddgdxx)
        result = K_B * ((x * (numer**2) / denom) - part1)
        return np.where(mask, result, np.nan)


    def heat_capacity_unc(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        def func(x, y, dgdx, ddgdxx, ddgdxy, ddgdyy):
            return (((x * ((dgdx - (y * ddgdxy))**2))
                     / ((2. * dgdx) + (x * ddgdxx)))
                    - ((y**2) * ddgdyy))
        stdev = self._committee_unc(
            x, y, [(1, 0), (2, 0), (1, 1), (0, 2)], func,
        )
        result = K_B * stdev
        return np.where(mask, np.abs(result), np.nan)
    

    def compressibility(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        dgdx, ddgdxx = self.g.eval_derivs(x, y, [(1, 0), (2, 0)])
        result = (2. +  (x * ddgdxx / dgdx)) / p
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
        result = (dgdx - (y * ddgdxy)) / ((2. * dgdx) + (x * ddgdxx))
        result = p * result / T
        return np.where(mask, result, np.nan)


    def thermal_pressure_coefficient_unc(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        def func(x, y, dgdx, ddgdxx, ddgdxy):
            return (dgdx - (y * ddgdxy)) / ((2. * dgdx) + (x * ddgdxx))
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
        result = p / (2. +  (x * ddgdxx / dgdx))
        return np.where(mask, result, np.nan)


    def isothermal_bulk_modulus_unc(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        def func(x, y, dgdx, ddgdxx):
            return 1. / (2. + (x * ddgdxx / dgdx))
        stdev = self._committee_unc(x, y, [(1, 0), (2, 0)], func)
        result = p * stdev
        return np.where(mask, np.abs(result), np.nan)
    

    def isentropic_bulk_modulus(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        vals = self.g.eval_derivs(x, y, [(1, 0), (2, 0), (1, 1), (0, 2)])
        dgdx, ddgdxx, ddgdxy, ddgdyy = vals
        numer = (y**2) * dgdx * ddgdyy
        part1 = x * ((dgdx - (y * ddgdxy))**2)
        part2 = (y**2) * ddgdyy * ((2. * dgdx) + (x * ddgdxx))
        result = -p * numer / (part1 - part2)
        return np.where(mask, result, np.nan)


    def isentropic_bulk_modulus_unc(self, p, T):
        mask, x, y, p, T = self._mask_and_cast_to_xy(p, T)
        def func(x, y, dgdx, ddgdxx, ddgdxy, ddgdyy):
            return (((y**2) * dgdx * ddgdyy)
                    / ((x * ((dgdx - (y * ddgdxy))**2))
                       - ((y**2) * ddgdyy * ((2. * dgdx) + (x * ddgdxx)))))
        stdev = self._committee_unc(
            x, y, [(1, 0), (2, 0), (1, 1), (0, 2)], func,
        )
        result = p * stdev
        return np.where(mask, np.abs(result), np.nan)
    
    
