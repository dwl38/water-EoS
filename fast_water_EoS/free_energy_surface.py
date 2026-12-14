import warnings
import numpy as np
from scipy.spatial import Delaunay, QhullError
from .func import FITTING_TAGS
from .func.ideal_gas_plus_bspline import IdealGasPlusBSpline
from .func.iapws import IAPWS95
from .func.gerg import GERG2008
from .constants import (K_B, PRESSURE_CONVERSION, CRITICAL_VOLUME,
                        CRITICAL_TEMPERATURE)
from .misc import broadcast_and_flatten, geom_mean


class FreeEnergySurface:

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

        self._V_ref = float(min(2.0 * np.min(V), 1.0 / np.mean(1.0 / V)))
        self._T_ref = float(min(2.0 * np.min(T), 1.0 / np.mean(1.0 / T)))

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
            rng = np.random.default_rng()
            self._committee = list()
            for _ in range(self._N_models):
                self._committee.append(self.f.get_bootstrap_model(rng))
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
                rng = np.random.default_rng()
                self._committee = list()
                for _ in range(self._N_models):
                    self._committee.append(self.f.get_bootstrap_model(rng))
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


    def free_energy(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        result = (K_B * T * self.f.f(x, y)) + self._U_offset
        return np.where(mask, result, np.nan)


    def free_energy_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        if self._committee is None:
            return np.zeros_like(x)
        query = [model.f(x, y) for model in self._committee]
        stdev = self._unc_multiplier * np.std(query, axis=0)
        result = K_B * T * stdev
        return np.where(mask, np.abs(result), np.nan)
        

    def internal_energy(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        result = (K_B * T * y * self.f.dfdy(x, y)) + self._U_offset
        return np.where(mask, result, np.nan)
        

    def internal_energy_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        if self._committee is None:
            return np.zeros_like(x)
        query = [model.dfdy(x, y) for model in self._committee]
        stdev = self._unc_multiplier * np.std(query, axis=0)
        result = K_B * T * y * stdev
        return np.where(mask, np.abs(result), np.nan)


    def entropy(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        result = K_B * ((y * self.f.dfdy(x, y)) - self.f.f(x, y))
        return np.where(mask, result, np.nan)


    def entropy_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        if self._committee is None:
            return np.zeros_like(x)
        query = [((y * model.dfdy(x, y)) - model.f(x, y))
                 for model in self._committee]
        stdev = self._unc_multiplier * np.std(query, axis=0)
        result = K_B * stdev
        return np.where(mask, np.abs(result), np.nan)
    

    def pressure(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        result = PRESSURE_CONVERSION * K_B * T * x * self.f.dfdx(x, y) / V
        return np.where(mask, result, np.nan)


    def pressure_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        if self._committee is None:
            return np.zeros_like(x)
        query = [model.dfdx(x, y) for model in self._committee]
        stdev = self._unc_multiplier * np.std(query, axis=0)
        result = PRESSURE_CONVERSION * K_B * T * x * stdev / V
        return np.where(mask, np.abs(result), np.nan)


    def heat_capacity(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        result = -K_B * (y**2) * self.f.ddfdyy(x, y)
        return np.where(mask, result, np.nan)


    def heat_capacity_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        if self._committee is None:
            return np.zeros_like(x)
        query = [model.ddfdyy(x, y) for model in self._committee]
        stdev = self._unc_multiplier * np.std(query, axis=0)
        result = -K_B * (y**2) * stdev
        return np.where(mask, np.abs(result), np.nan)
    

    def compressibility(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        denom = ((2. * self.f.dfdx(x, y)) + (x * self.f.ddfdxx(x, y))) * x
        result = V / (PRESSURE_CONVERSION * K_B * T * denom)
        return np.where(mask, result, np.nan)


    def compressibility_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        if self._committee is None:
            return np.zeros_like(x)
        query = [
            (1. / (((2. * model.dfdx(x, y)) + (x * model.ddfdxx(x, y))) * x))
            for model in self._committee
        ]
        stdev = self._unc_multiplier * np.std(query, axis=0)
        result = V * stdev / (PRESSURE_CONVERSION * K_B * T)
        return np.where(mask, np.abs(result), np.nan)


    def thermal_pressure_coefficient(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        numer = x * (self.f.dfdx(x, y) - (y * self.f.ddfdxy(x, y)))
        result = PRESSURE_CONVERSION * K_B * numer / V
        return np.where(mask, result, np.nan)


    def thermal_pressure_coefficient_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        if self._committee is None:
            return np.zeros_like(x)
        query = [
            (x * (model.dfdx(x, y) - (y * model.ddfdxy(x, y))))
            for model in self._committee
        ]
        stdev = self._unc_multiplier * np.std(query, axis=0)
        result = PRESSURE_CONVERSION * K_B * stdev / V
        return np.where(mask, np.abs(result), np.nan)


    def thermal_expansion_coefficient(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        numer = self.f.dfdx(x, y) - (y * self.f.ddfdxy(x, y))
        denom = (2. * self.f.dfdx(x, y)) + (x * self.f.ddfdxx(x, y))
        result = numer / (T * denom)
        return np.where(mask, result, np.nan)


    def thermal_expansion_coefficient_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        if self._committee is None:
            return np.zeros_like(x)
        query = [
            ((model.dfdx(x, y) - (y * model.ddfdxy(x, y)))
             / ((2. * model.dfdx(x, y)) + (x * model.ddfdxx(x, y))))
            for model in self._committee
        ]
        stdev = self._unc_multiplier * np.std(query, axis=0)
        result = stdev / T
        return np.where(mask, np.abs(result), np.nan)


    def isobaric_heat_capacity(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        part1 = (y**2) * self.f.ddfdyy(x, y)
        numer = self.f.dfdx(x, y) - (y * self.f.ddfdxy(x, y))
        denom = (2. * self.f.dfdx(x, y)) + (x * self.f.ddfdxx(x, y))
        result = K_B * ((x * (numer**2) / denom) - part1)
        return np.where(mask, result, np.nan)


    def isobaric_heat_capacity_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        if self._committee is None:
            return np.zeros_like(x)
        query = [
            (((x * ((model.dfdx(x, y) - (y * model.ddfdxy(x, y)))**2))
              / ((2. * model.dfdx(x, y)) + (x * model.ddfdxx(x, y))))
             - ((y**2) * model.ddfdyy(x, y)))
            for model in self._committee
        ]
        stdev = self._unc_multiplier * np.std(query, axis=0)
        result = K_B * stdev
        return np.where(mask, np.abs(result), np.nan)
    

    def isothermal_bulk_modulus(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        numer = ((2. * self.f.dfdx(x, y)) + (x * self.f.ddfdxx(x, y))) * x
        result = (PRESSURE_CONVERSION * K_B * T * numer) / V
        return np.where(mask, result, np.nan)


    def isothermal_bulk_modulus_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        if self._committee is None:
            return np.zeros_like(x)
        query = [
            (((2. * model.dfdx(x, y)) + (x * model.ddfdxx(x, y))) * x)
            for model in self._committee
        ]
        stdev = self._unc_multiplier * np.std(query, axis=0)
        result = (PRESSURE_CONVERSION * K_B * T * stdev) / V
        return np.where(mask, np.abs(result), np.nan)
    

    def isentropic_bulk_modulus(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        part1 = ((2. * self.f.dfdx(x, y)) + (x * self.f.ddfdxx(x, y))) * x
        numer = (self.f.dfdx(x, y) - (y * self.f.ddfdxy(x, y))) * x
        denom = (y**2) * self.f.ddfdyy(x, y)
        result = part1 - ((numer**2) / denom)
        result = PRESSURE_CONVERSION * K_B * T * result / V
        return np.where(mask, result, np.nan)


    def isentropic_bulk_modulus_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        if self._committee is None:
            return np.zeros_like(x)
        query = [
            ((((2. * model.dfdx(x, y)) + (x * model.ddfdxx(x, y))) * x)
             - ((((model.dfdx(x, y) - (y * model.ddfdxy(x, y))) * x)**2)
                / ((y**2) * model.ddfdyy(x, y))))
            for model in self._committee
        ]
        stdev = self._unc_multiplier * np.std(query, axis=0)
        result = PRESSURE_CONVERSION * K_B * T * stdev / V
        return np.where(mask, np.abs(result), np.nan)
    

    def volume_at_p(self, p, T, *, init_guess=None, tol=1.e-12,
                    max_iter=10000):
        target = p * self._V_ref / (PRESSURE_CONVERSION * K_B * T)
        x = 1. if init_guess is None else (self._V_ref / init_guess)
        y = self._T_ref / T
        max_value = 1. / abs(tol)
        for _ in range(max_iter):
            numer = (x**2) * self.f.dfdx(x, y)
            denom = (2. * self.f.dfdx(x, y)) + (x * self.f.ddfdxx(x, y))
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
    
