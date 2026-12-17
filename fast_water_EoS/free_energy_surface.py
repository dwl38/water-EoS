import warnings
import numpy as np
from scipy.spatial import Delaunay, QhullError
from ._fes import _FES
from .func import FITTING_TAGS
from .func.ideal_gas_plus_bspline import IdealGasPlusBSpline
from .func.iapws import IAPWS95
from .func.gerg import GERG2008
from .constants import (K_B, PRESSURE_CONVERSION, CRITICAL_VOLUME,
                        CRITICAL_TEMPERATURE)
from .misc import broadcast_and_flatten, geom_mean, harm_mean


class FreeEnergySurface(_FES):
    """Represents a free energy surface `F(V, T)`. The fit is performed in
    terms of the dimensionless free energy as a function of reduced density
    and reduced inverse temperature:
    ```
    x  =  V₀ / V ,
    y  =  T₀ / T ,
    F(V, T)  =  kT f(x, y) ,
    ```

    where `V₀`  and `T₀` are arbitrary reference volumes and temperatures
    respectively.

    Parameters
    ----------
    model : {'bspline', 'iapws', 'gerg'}, optional
        Model for the equation of state `f(x, y)`. Some of these choices
        correspond to flexible models, which are designed to be fitted onto
        user-supplied thermodynamic data, whereas some correspond to fixed
        presets from literature (typically based on experimental data).
        Possible options are:

        - 'bspline': A flexible model based on B-splines, which are local
          basis functions guaranteeing well-regularized interpolation.
          Specifically, the free energy function `f(x, y)` is expressed as an
          ideal gas part plus a residual part, where the residual part is
          fitted using 4th-order B-splines; the resulting model is purely
          interpolatory, and reverts back to the ideal gas when far outside
          the rectangular domain bounded by the provided data.
        - 'iapws': The IAPWS-95 equation of state, a fixed preset.
        - 'gerg': The GERG-2008 equation of state, a fixed preset.

        The default option is `bspline`.
    dof : int or float, optional
        Number of degrees of freedom per particle, for the ideal gas baseline
        used in the flexible models. This parameter is ignored for fixed
        presets. Defaults to 6, which is the rigid triatomic case.
    N_models : int, optional
        Number of internal models for bootstrapping estimation of flexible
        model uncertainties. This parameter is ignored for fixed presets.
        Defaults to 200.

    Notes
    -----
    FreeEnergySurface includes a range of methods for calculating various
    thermodynamic observables; for example, the `pressure(V, T)` method
    calculates the pressures corresponding to the given volumes `V` and
    temperatures `T`. These methods share certain behaviors:

    - Each method is accompanied by another corresponding method, with
    `_unc` appended to its name, which reports the associated uncertainty
    based on statistical bootstrapping of an ensemble of models; for example,
    `pressure(V, T)` has `pressure_unc(V, T)`.

        - For fixed models, e.g. IAPWS-95 and GERG-2008, the reported
        uncertainty is always zero.

    - Regardless of the input shape, the output is always returned as a 1D
    ndarray, corresponding to flattened copies of the input `V` and `T`. This
    includes when `V` and `T` are provided as single floating point numbers.

    - For flexible models, input points lying outside of the convex hull of
    the provided fitting data will return NaN; for fixed models, any input
    will always return a valid (but not necessarily meaningful) output.
    """

    def __init__(self, method=None, dof=6, N_models=200):
        if method is None or method == 'bspline':
            self.f = None
            self._method = 'bspline'
            self._dof = float(dof)
            self._N_models = int(N_models)
            self._fixed_preset = False
        elif method == 'iapws':
            self.f = IAPWS95()
            self._method = 'iapws'
            self._dof = 6.0
            self._N_models = 0
            self._fixed_preset = True
        elif method == 'gerg':
            self.f = GERG2008()
            self._method = 'gerg'
            self._dof = 6.0
            self._N_models = 0
            self._fixed_preset = True
        else:
            raise RuntimeError(f'method "{method}" not recognized!')
        self._V_ref = CRITICAL_VOLUME
        self._T_ref = CRITICAL_TEMPERATURE
        self._U_offset = 0.0
        self._committee = None
        self._unc_multiplier = 1.0
        self._convex_hull_eqns = None
    

    def fit_to_data(
            self, V, T, p, p_err, U, U_err,
            Cv=np.nan, Cv_err=np.nan, gamma=np.nan, gamma_err=np.nan,
        ):
        
        if self._fixed_preset:
            self._V_ref = CRITICAL_VOLUME
            self._T_ref = CRITICAL_TEMPERATURE
            self._U_offset = 0.0
            self._committee = None
            self._unc_multiplier = 1.0
            self._convex_hull_eqns = None
            warnings.warn('Cannot fit onto fixed functional form!',
                          UserWarning)
            return None

        inputs = broadcast_and_flatten(V, T, p, p_err, U, U_err, Cv, Cv_err,
                                       gamma, gamma_err)
        V, T, p, p_err, U, U_err, Cv, Cv_err, gamma, gamma_err = inputs
        if np.any(np.isnan(V)) or np.any(np.isnan(T)):
            raise RuntimeError('Invalid (V, T) point found!')

        self._V_ref = float(min(2.0 * np.min(V), harm_mean(V)))
        self._T_ref = float(min(2.0 * np.min(T), harm_mean(T)))

        x = self._V_ref / V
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
            valid = np.isfinite(U)
            self._U_offset = float(
                np.dot(weights[valid], U[valid]) / np.sum(weights[valid])
            )
            edges = triangulation.convex_hull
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
            self._U_offset = np.nanmean(U)
            self._convex_hull_eqns = None

        full_x, full_y = list(), list()
        data, data_err, data_tags = list(), list(), list()

        p_red = p * V / (PRESSURE_CONVERSION * K_B * T)
        p_red_err = p_err * V / (PRESSURE_CONVERSION * K_B * T)
        valid = np.isfinite(p_red) & np.isfinite(p_red_err)
        count = np.count_nonzero(valid)
        if count < 1:
            raise RuntimeError('No valid pressure data found!')
        full_x.extend(x[valid])
        full_y.extend(y[valid])
        data.extend(p_red[valid])
        data_err.extend(p_red_err[valid])
        data_tags.extend([FITTING_TAGS['xdfdx'],] * count)

        U_red = (U - self._U_offset) / (K_B * T)
        U_red_err = U_err / (K_B * T)
        valid = np.isfinite(U_red) & np.isfinite(U_red_err)
        count = np.count_nonzero(valid)
        if count < 1:
            raise RuntimeError('No valid internal energy data found!')
        full_x.extend(x[valid])
        full_y.extend(y[valid])
        data.extend(U_red[valid])
        data_err.extend(U_red_err[valid])
        data_tags.extend([FITTING_TAGS['ydfdy'],] * count)

        Cv_red = -Cv / K_B
        Cv_red_err = Cv_err / K_B
        valid = np.isfinite(Cv_red) & np.isfinite(Cv_red_err)
        count = np.count_nonzero(valid)
        if count > 0:
            full_x.extend(x[valid])
            full_y.extend(y[valid])
            data.extend(Cv_red[valid])
            data_err.extend(Cv_red_err[valid])
            data_tags.extend([FITTING_TAGS['y2ddfdyy'],] * count)

        gamma_red = gamma * V / (PRESSURE_CONVERSION * K_B)
        gamma_red_err = gamma_err * V / (PRESSURE_CONVERSION * K_B)
        valid = np.isfinite(gamma_red) & np.isfinite(gamma_red_err)
        count = np.count_nonzero(valid)
        if count > 0:
            full_x.extend(x[valid])
            full_y.extend(y[valid])
            data.extend(gamma_red[valid])
            data_err.extend(gamma_red_err[valid])
            data_tags.extend([FITTING_TAGS['xdfdx-xyddfdxy'],] * count)

        self.f = IdealGasPlusBSpline(dof=self._dof)
        self.f.fit(full_x, full_y, data, data_err, data_tags)

        if self._N_models > 0:
            self._committee = self.f.get_bootstrap_committee(
                np.random.default_rng(82901), self._N_models,
            )
            self._unc_multiplier = 1.0
            def _unc_ratio(obs_err, pred_err) -> float:
                unc_ratios = obs_err / pred_err(V, T)
                idx = np.isfinite(unc_ratios)
                if np.count_nonzero(idx) < 4:
                    return 1.0
                return geom_mean(unc_ratios[idx])
            a = _unc_ratio(p_err, self.pressure_unc)
            b = _unc_ratio(U_err, self.internal_energy_unc)
            c = _unc_ratio(Cv_err, self.heat_capacity_unc)
            d = _unc_ratio(gamma_err, self.thermal_pressure_coefficient_unc)
            self._unc_multiplier = max(geom_mean([a, b, c, d]), 1.0)
        else:
            self._committee = None
            self._unc_multiplier = 1.0


    def get_params(self, prefix=''):
        params = {
            prefix + 'object_type': 'FreeEnergySurface',
            prefix + 'method': str(self._method),
            prefix + 'dof': float(self._dof),
            prefix + 'N_models': int(self._N_models),
            prefix + 'fixed_preset': bool(self._fixed_preset),
            prefix + 'V_ref': float(self._V_ref),
            prefix + 'T_ref': float(self._T_ref),
            prefix + 'U_offset': float(self._U_offset),
            prefix + 'unc_multiplier': float(self._unc_multiplier),
        }
        if self._convex_hull_eqns is not None:
            params[prefix + 'convex_hull_eqns'] = self._convex_hull_eqns
        if (self._method == 'bspline') and (self.f is not None):
            params.update(self.f.get_params(prefix + 'f_'))
        return params
    

    def load_params(self, params, prefix=''):
        self._method = str(params[prefix + 'method'])
        self._dof = float(params[prefix + 'dof'])
        self._N_models = int(params[prefix + 'N_models'])
        self._fixed_preset = bool(params[prefix + 'fixed_preset'])
        self._V_ref = float(params[prefix + 'V_ref'])
        self._T_ref = float(params[prefix + 'T_ref'])
        self._U_offset = float(params[prefix + 'U_offset'])
        self._unc_multiplier = float(params[prefix + 'unc_multiplier'])
        if (prefix + 'convex_hull_eqns') in params:
            self._convex_hull_eqns = params[prefix + 'convex_hull_eqns']
        else:
            self._convex_hull_eqns = None
        if self._method == 'bspline':
            if (prefix + 'f_px') in params:
                self.f = IdealGasPlusBSpline(dof=self._dof)
                self.f.load_params(params, prefix + 'f_')
            else:
                self.f = None
            if (self.f is not None) and (self._N_models > 0):
                self._committee = self.f.get_bootstrap_committee(
                    np.random.default_rng(82901), self._N_models,
                )
            else:
                self._committee = None
        elif self._method == 'iapws':
            self.f = IAPWS95()
            self._committee = None
        elif self._method == 'gerg':
            self.f = GERG2008()
            self._committee = None
        else:
            raise RuntimeError(f'method "{self._method}" not recognized!')


    def load_from_file(self, file):
        loaded = np.load(file)
        if 'object_type' not in loaded:
            raise IOError('Invalid file!')
        elif loaded['object_type'] != 'FreeEnergySurface':
            raise IOError('Wrong file type!')
        self.load_params(loaded)
        loaded.close()


    def save_to_file(self, file):
        np.savez_compressed(file, **self.get_params())


    def _mask_and_cast_to_xy(self, V, T):
        V, T = broadcast_and_flatten(V, T)
        x, y = self._V_ref / V, self._T_ref / T
        if self._convex_hull_eqns is None:
            return np.full_like(x, True), x, y, V, T
        points = np.column_stack([x, y])
        signed_dist = ((points @ self._convex_hull_eqns[:,:-1].T)
                       + self._convex_hull_eqns[:,-1])
        return np.all(signed_dist < 1.0e-12, axis=1), x, y, V, T


    def _committee_unc(self, x, y, derivs, func):
        if self._committee is None:
            return np.zeros_like(x)
        return self._unc_multiplier * self._committee.std(x, y, derivs, func)


    def free_energy(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        result = (K_B * T * self.f.f(x, y)) + self._U_offset
        return np.where(mask, result, np.nan)


    def free_energy_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        stdev = self._committee_unc(x, y, [(0, 0),], lambda x, y, f: f)
        result = K_B * T * stdev
        return np.where(mask, np.abs(result), np.nan)
        

    def internal_energy(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        result = (K_B * T * y * self.f.dfdy(x, y)) + self._U_offset
        return np.where(mask, result, np.nan)
        

    def internal_energy_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        stdev = self._committee_unc(x, y, [(0, 1),], lambda x, y, dfdy: dfdy)
        result = K_B * T * y * stdev
        return np.where(mask, np.abs(result), np.nan)
        

    def enthalpy(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        dfdx, dfdy = self.f.eval_derivs(x, y, [(1, 0), (0, 1)])
        result = (K_B * T * ((x * dfdx) + (y * dfdy))) + self._U_offset
        return np.where(mask, result, np.nan)
        

    def enthalpy_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        def func(x, y, dfdx, dfdy):
            return (x * dfdx) + (y * dfdy)
        stdev = self._committee_unc(x, y, [(1, 0), (0, 1)], func)
        result = K_B * T * stdev
        return np.where(mask, np.abs(result), np.nan)


    def gibbs_free_energy(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        f, dfdx = self.f.eval_derivs(x, y, [(0, 0), (1, 0)])
        result = (K_B * T * (f + (x * dfdx))) + self._U_offset
        return np.where(mask, result, np.nan)


    def gibbs_free_energy_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        stdev = self._committee_unc(
            x, y, [(0, 0), (1, 0)], lambda x, y, f, dfdx: f + (x * dfdx),
        )
        result = K_B * T * stdev
        return np.where(mask, np.abs(result), np.nan)


    def entropy(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        f, dfdy = self.f.eval_derivs(x, y, [(0, 0), (0, 1)])
        result = K_B * ((y * dfdy) - f)
        return np.where(mask, result, np.nan)


    def entropy_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        stdev = self._committee_unc(
            x, y, [(0, 0), (0, 1)], lambda x, y, f, dfdy: (y * dfdy) - f,
        )
        result = K_B * stdev
        return np.where(mask, np.abs(result), np.nan)
    

    def pressure(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        result = PRESSURE_CONVERSION * K_B * T * x * self.f.dfdx(x, y) / V
        return np.where(mask, result, np.nan)


    def pressure_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        stdev = self._committee_unc(x, y, [(1, 0),], lambda x, y, dfdx: dfdx)
        result = PRESSURE_CONVERSION * K_B * T * x * stdev / V
        return np.where(mask, np.abs(result), np.nan)


    def heat_capacity(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        result = -K_B * (y**2) * self.f.ddfdyy(x, y)
        return np.where(mask, result, np.nan)


    def heat_capacity_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        stdev = self._committee_unc(x, y, [(0, 2),],
                                    lambda x, y, ddfdyy: ddfdyy)
        result = -K_B * (y**2) * stdev
        return np.where(mask, np.abs(result), np.nan)
    

    def compressibility(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        dfdx, ddfdxx = self.f.eval_derivs(x, y, [(1, 0), (2, 0)])
        denom = ((2. * dfdx) + (x * ddfdxx)) * x
        result = V / (PRESSURE_CONVERSION * K_B * T * denom)
        return np.where(mask, result, np.nan)


    def compressibility_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        def func(x, y, dfdx, ddfdxx):
            return 1. / (((2. * dfdx) + (x * ddfdxx)) * x)
        stdev = self._committee_unc(x, y, [(1, 0), (2, 0)], func)
        result = V * stdev / (PRESSURE_CONVERSION * K_B * T)
        return np.where(mask, np.abs(result), np.nan)


    def thermal_pressure_coefficient(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        dfdx, ddfdxy = self.f.eval_derivs(x, y, [(1, 0), (1, 1)])
        result = PRESSURE_CONVERSION * K_B * x * (dfdx - (y * ddfdxy)) / V
        return np.where(mask, result, np.nan)


    def thermal_pressure_coefficient_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        stdev = self._committee_unc(
            x, y, [(1, 0), (1, 1)],
            lambda x, y, dfdx, ddfdxy: x * (dfdx - (y * ddfdxy)),
        )
        result = PRESSURE_CONVERSION * K_B * stdev / V
        return np.where(mask, np.abs(result), np.nan)


    def thermal_expansion_coefficient(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        vals = self.f.eval_derivs(x, y, [(1, 0), (2, 0), (1, 1)])
        dfdx, ddfdxx, ddfdxy = vals
        result = (dfdx - (y * ddfdxy)) / (T * ((2. * dfdx) + (x * ddfdxx)))
        return np.where(mask, result, np.nan)


    def thermal_expansion_coefficient_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        def func(x, y, dfdx, ddfdxx, ddfdxy):
            return (dfdx - (y * ddfdxy)) / ((2. * dfdx) + (x * ddfdxx))
        stdev = self._committee_unc(x, y, [(1, 0), (2, 0), (1, 1)], func)
        result = stdev / T
        return np.where(mask, np.abs(result), np.nan)


    def isobaric_heat_capacity(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        vals = self.f.eval_derivs(x, y, [(1, 0), (2, 0), (1, 1), (0, 2)])
        dfdx, ddfdxx, ddfdxy, ddfdyy = vals
        part1 = (y**2) * ddfdyy
        numer = dfdx - (y * ddfdxy)
        denom = (2. * dfdx) + (x * ddfdxx)
        result = K_B * ((x * (numer**2) / denom) - part1)
        return np.where(mask, result, np.nan)


    def isobaric_heat_capacity_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        def func(x, y, dfdx, ddfdxx, ddfdxy, ddfdyy):
            return (((x * ((dfdx - (y * ddfdxy))**2))
                     / ((2. * dfdx) + (x * ddfdxx)))
                    - ((y**2) * ddfdyy))
        stdev = self._committee_unc(
            x, y, [(1, 0), (2, 0), (1, 1), (0, 2)], func,
        )
        result = K_B * stdev
        return np.where(mask, np.abs(result), np.nan)
    

    def isothermal_bulk_modulus(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        dfdx, ddfdxx = self.f.eval_derivs(x, y, [(1, 0), (2, 0)])
        numer = ((2. * dfdx) + (x * ddfdxx)) * x
        result = (PRESSURE_CONVERSION * K_B * T * numer) / V
        return np.where(mask, result, np.nan)


    def isothermal_bulk_modulus_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        stdev = self._committee_unc(
            x, y, [(1, 0), (2, 0)],
            lambda x, y, dfdx, ddfdxx: ((2. * dfdx) + (x * ddfdxx)) * x,
        )
        result = (PRESSURE_CONVERSION * K_B * T * stdev) / V
        return np.where(mask, np.abs(result), np.nan)
    

    def isentropic_bulk_modulus(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        vals = self.f.eval_derivs(x, y, [(1, 0), (2, 0), (1, 1), (0, 2)])
        dfdx, ddfdxx, ddfdxy, ddfdyy = vals
        part1 = ((2. * dfdx) + (x * ddfdxx)) * x
        part2 = (((dfdx - (y * ddfdxy)) * x)**2) / ((y**2) * ddfdyy)
        result = PRESSURE_CONVERSION * K_B * T * (part1 - part2) / V
        return np.where(mask, result, np.nan)


    def isentropic_bulk_modulus_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        def func(x, y, dfdx, ddfdxx, ddfdxy, ddfdyy):
            return ((((2. * dfdx) + (x * ddfdxx)) * x)
                    - ((((dfdx - (y * ddfdxy)) * x)**2) / ((y**2) * ddfdyy)))
        stdev = self._committee_unc(
            x, y, [(1, 0), (2, 0), (1, 1), (0, 2)], func,
        )
        result = PRESSURE_CONVERSION * K_B * T * stdev / V
        return np.where(mask, np.abs(result), np.nan)
    

    def volume_at_p(self, p, T, *, init_guess=None, tol=1.e-12,
                    max_iter=10000):
        target = p * self._V_ref / (PRESSURE_CONVERSION * K_B * T)
        x = 1. if init_guess is None else (self._V_ref / init_guess)
        y = self._T_ref / T
        max_value = 1. / abs(tol)
        for _ in range(max_iter):
            dfdx, ddfdxx = self.f.eval_derivs(x, y, [(1, 0), (2, 0)])
            numer = (x**2) * dfdx
            denom = (2. * dfdx) + (x * ddfdxx)
            delta = ((numer - target) / (x * denom)).item()
            if abs(delta) > (0.3 * x):
                x -= np.sign(delta) * 0.3 * x
            else:
                x -= delta
            if self._convex_hull_eqns is None:
                if x < tol:
                    return np.inf
                elif x > max_value:
                    return 0.0
            else:
                point = np.asarray([x, y], dtype=float)
                signed_dist = ((point @ self._convex_hull_eqns[:,:-1].T)
                                + self._convex_hull_eqns[:,-1])
                if not(np.max(signed_dist) < 1.0e-12):
                    return np.nan
            if abs(delta) < tol:
                return float(self._V_ref / x)
        return np.nan
    
