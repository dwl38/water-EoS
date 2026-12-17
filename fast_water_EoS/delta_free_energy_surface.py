import numpy as np
from scipy.spatial import Delaunay, QhullError
from ._fes import _FES
from .func import FITTING_TAGS
from .func.bspline import BSpline
from .free_energy_surface import FreeEnergySurface
from .constants import (K_B, PRESSURE_CONVERSION, CRITICAL_VOLUME,
                        CRITICAL_TEMPERATURE)
from .misc import broadcast_and_flatten, geom_mean, harm_mean


def _sq_sum(a, b):
    return np.sqrt((a**2) + (b**2))


class DeltaFreeEnergySurface(_FES):
    """Represents a delta-model free energy surface `F(V, T)`, added as a
    perturbation above some known baseline. The fit is performed in terms of
    the dimensionless free energy as a function of reduced density and
    reduced inverse temperature:
    ```
    x  =  V₀ / V ,
    y  =  T₀ / T ,
    F(V, T)  =  kT (f₁(x, y) + f₂(x, y)),
    ```

    where `V₀`  and `T₀` are arbitrary reference volumes and temperatures
    respectively, and `f₁` and `f₂` are the baseline and "delta" models.

    The "delta" model `f₂(x, y)` is fitted using 4th-order B-splines.

    Parameters
    ----------
    baseline : instance of FreeEnergySurface or str
        Baseline model for the initial equation of state `f₁(x, y)`. This is
        either supplied as a pre-constructed FreeEnergySurface, which may
        itself be fitted to arbitrary input data or be a fixed preset; or
        supplied as one of the string literals 'iapws' or 'gerg', which sets
        the baseline model to be the IAPWS-95 or GERG-2008 equations of state
        respectively.
    N_models : int, optional
        Number of internal models for bootstrapping estimation of flexible
        model uncertainties. Defaults to 200.

    Notes
    -----
    DeltaFreeEnergySurface includes the same methods as FreeEnergySurface for
    calculating various thermodynamic observables, with generally similar
    behaviors. However, the uncertainty estimation for certain observables,
    which cannot be expressed linearly as a sum of the baseline and "delta"
    models' predictions, is evaluted using uncorrelated linear propagation
    rather than bootstrapping, giving possibly overestimated uncertainties.
    This is noted in the relevant observables' docstrings.
    """

    def __init__(self, baseline=None, N_models=200):

        if baseline is None:
            self._baseline = FreeEnergySurface()
        elif isinstance(baseline, _FES):
            self._baseline = baseline
        elif isinstance(baseline, str):
            self._baseline = FreeEnergySurface(baseline)
        else:
            raise RuntimeError('unrecognized type for `baseline`')
        self.f = None
        self._N_models = int(N_models)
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

        inputs = broadcast_and_flatten(V, T, p, p_err, U, U_err, Cv, Cv_err,
                                       gamma, gamma_err)
        V, T, p, p_err, U, U_err, Cv, Cv_err, gamma, gamma_err = inputs
        if np.any(np.isnan(V)) or np.any(np.isnan(T)):
            raise RuntimeError('Invalid (V, T) point found!')

        self._V_ref = float(min(2.0 * np.min(V), harm_mean(V)))
        self._T_ref = float(min(2.0 * np.min(T), harm_mean(T)))

        x = self._V_ref / V
        y = self._T_ref / T

        delta_p = p - self._baseline.pressure(V, T)
        delta_U = U - self._baseline.internal_energy(V, T)
        delta_Cv = Cv - self._baseline.heat_capacity(V, T)
        delta_gamma = (gamma
                       - self._baseline.thermal_pressure_coefficient(V, T))

        delta_p_err = _sq_sum(p_err, self._baseline.pressure_unc(V, T))
        delta_U_err = _sq_sum(U_err, self._baseline.internal_energy_unc(V, T))
        delta_Cv_err = _sq_sum(Cv_err, self._baseline.heat_capacity_unc(V, T))
        delta_gamma_err = _sq_sum(
            gamma_err, self._baseline.thermal_pressure_coefficient_unc(V, T),
        )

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
            valid = np.isfinite(delta_U)
            self._U_offset = float(np.dot(weights[valid], delta_U[valid])
                                   / np.sum(weights[valid]))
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
            self._U_offset = np.nanmean(delta_U)
            self._convex_hull_eqns = None

        full_x, full_y = list(), list()
        data, data_err, data_tags = list(), list(), list()

        p_red = delta_p * V / (PRESSURE_CONVERSION * K_B * T)
        p_red_err = delta_p_err * V / (PRESSURE_CONVERSION * K_B * T)
        valid = np.isfinite(p_red) & np.isfinite(p_red_err)
        count = np.count_nonzero(valid)
        if count < 1:
            raise RuntimeError('No valid pressure data found!')
        full_x.extend(x[valid])
        full_y.extend(y[valid])
        data.extend(p_red[valid])
        data_err.extend(p_red_err[valid])
        data_tags.extend([FITTING_TAGS['xdfdx'],] * count)

        U_red = (delta_U - self._U_offset) / (K_B * T)
        U_red_err = delta_U_err / (K_B * T)
        valid = np.isfinite(U_red) & np.isfinite(U_red_err)
        count = np.count_nonzero(valid)
        if count < 1:
            raise RuntimeError('No valid internal energy data found!')
        full_x.extend(x[valid])
        full_y.extend(y[valid])
        data.extend(U_red[valid])
        data_err.extend(U_red_err[valid])
        data_tags.extend([FITTING_TAGS['ydfdy'],] * count)

        Cv_red = -delta_Cv / K_B
        Cv_red_err = delta_Cv_err / K_B
        valid = np.isfinite(Cv_red) & np.isfinite(Cv_red_err)
        count = np.count_nonzero(valid)
        if count > 0:
            full_x.extend(x[valid])
            full_y.extend(y[valid])
            data.extend(Cv_red[valid])
            data_err.extend(Cv_red_err[valid])
            data_tags.extend([FITTING_TAGS['y2ddfdyy'],] * count)

        gamma_red = delta_gamma * V / (PRESSURE_CONVERSION * K_B)
        gamma_red_err = delta_gamma_err * V / (PRESSURE_CONVERSION * K_B)
        valid = np.isfinite(gamma_red) & np.isfinite(gamma_red_err)
        count = np.count_nonzero(valid)
        if count > 0:
            full_x.extend(x[valid])
            full_y.extend(y[valid])
            data.extend(gamma_red[valid])
            data_err.extend(gamma_red_err[valid])
            data_tags.extend([FITTING_TAGS['xdfdx-xyddfdxy'],] * count)

        self.f = BSpline()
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
            prefix + 'object_type': 'DeltaFreeEnergySurface',
            prefix + 'N_models': int(self._N_models),
            prefix + 'V_ref': float(self._V_ref),
            prefix + 'T_ref': float(self._T_ref),
            prefix + 'U_offset': float(self._U_offset),
            prefix + 'unc_multiplier': float(self._unc_multiplier),
        }
        if self._convex_hull_eqns is not None:
            params[prefix + 'convex_hull_eqns'] = self._convex_hull_eqns
        if self.f is not None:
            params.update(self.f.get_params(prefix + 'f_'))
        params.update(self._baseline.get_params(prefix + 'baseline_'))
        return params
    

    def load_params(self, params, prefix=''):
        self._N_models = int(params[prefix + 'N_models'])
        self._V_ref = float(params[prefix + 'V_ref'])
        self._T_ref = float(params[prefix + 'T_ref'])
        self._U_offset = float(params[prefix + 'U_offset'])
        self._unc_multiplier = float(params[prefix + 'unc_multiplier'])
        if (prefix + 'convex_hull_eqns') in params:
            self._convex_hull_eqns = params[prefix + 'convex_hull_eqns']
        else:
            self._convex_hull_eqns = None
        if (prefix + 'f_px') in params:
            self.f = BSpline()
            self.f.load_params(params, prefix + 'f_')
        else:
            self.f = None
        if (self.f is not None) and (self._N_models > 0):
            self._committee = self.f.get_bootstrap_committee(
                np.random.default_rng(82901), self._N_models,
            )
        else:
            self._committee = None
        if params[prefix + 'baseline_object_type'] == 'FreeEnergySurface':
            self._baseline = FreeEnergySurface()
        elif (params[prefix + 'baseline_object_type']
              == 'DeltaFreeEnergySurface'):
            self._baseline = DeltaFreeEnergySurface()
        self._baseline.load_params(params, prefix + 'baseline_')


    def load_from_file(self, file):
        loaded = np.load(file)
        if 'object_type' not in loaded:
            raise IOError('Invalid file!')
        elif loaded['object_type'] != 'DeltaFreeEnergySurface':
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
        total = result + self._baseline.free_energy(V, T)
        return np.where(mask, total, np.nan)


    def free_energy_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        if self._committee is None:
            return self._baseline.free_energy_unc(V, T)
        stdev = self._committee.std(x, y, [(0, 0),], lambda x, y, f: f)
        result = K_B * T * stdev
        total = _sq_sum(result, self._baseline.free_energy_unc(V, T))
        return np.where(mask, self._unc_multiplier * total, np.nan)
        

    def internal_energy(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        result = (K_B * T * y * self.f.dfdy(x, y)) + self._U_offset
        total = result + self._baseline.internal_energy(V, T)
        return np.where(mask, total, np.nan)
        

    def internal_energy_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        if self._committee is None:
            return self._baseline.internal_energy_unc(V, T)
        stdev = self._committee.std(x, y, [(0, 1),], lambda x, y, dfdy: dfdy)
        result = K_B * T * y * stdev
        total = _sq_sum(result, self._baseline.internal_energy_unc(V, T))
        return np.where(mask, self._unc_multiplier * total, np.nan)
        

    def enthalpy(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        dfdx, dfdy = self.f.eval_derivs(x, y, [(1, 0), (0, 1)])
        result = (K_B * T * ((x * dfdx) + (y * dfdy))) + self._U_offset
        total = result + self._baseline.enthalpy(V, T)
        return np.where(mask, total, np.nan)
        

    def enthalpy_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        if self._committee is None:
            return self._baseline.enthalpy_unc(V, T)
        def func(x, y, dfdx, dfdy):
            return (x * dfdx) + (y * dfdy)
        stdev = self._committee.std(x, y, [(1, 0), (0, 1)], func)
        result = K_B * T * stdev
        total = _sq_sum(result, self._baseline.enthalpy_unc(V, T))
        return np.where(mask, self._unc_multiplier * total, np.nan)


    def gibbs_free_energy(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        f, dfdx = self.f.eval_derivs(x, y, [(0, 0), (1, 0)])
        result = (K_B * T * (f + (x * dfdx))) + self._U_offset
        total = result + self._baseline.gibbs_free_energy(V, T)
        return np.where(mask, total, np.nan)


    def gibbs_free_energy_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        if self._committee is None:
            return self._baseline.gibbs_free_energy_unc(V, T)
        stdev = self._committee.std(
            x, y, [(0, 0), (1, 0)], lambda x, y, f, dfdx: f + (x * dfdx),
        )
        result = K_B * T * stdev
        total = _sq_sum(result, self._baseline.gibbs_free_energy_unc(V, T))
        return np.where(mask, self._unc_multiplier * total, np.nan)


    def entropy(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        f, dfdy = self.f.eval_derivs(x, y, [(0, 0), (0, 1)])
        result = K_B * ((y * dfdy) - f)
        total = result + self._baseline.entropy(V, T)
        return np.where(mask, total, np.nan)


    def entropy_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        if self._committee is None:
            return self._baseline.entropy_unc(V, T)
        stdev = self._committee.std(
            x, y, [(0, 0), (0, 1)], lambda x, y, f, dfdy: (y * dfdy) - f,
        )
        result = K_B * stdev
        total = _sq_sum(result, self._baseline.entropy_unc(V, T))
        return np.where(mask, self._unc_multiplier * total, np.nan)
    

    def pressure(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        result = PRESSURE_CONVERSION * K_B * T * x * self.f.dfdx(x, y) / V
        total = result + self._baseline.pressure(V, T)
        return np.where(mask, total, np.nan)


    def pressure_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        if self._committee is None:
            return self._baseline.pressure_unc(V, T)
        stdev = self._committee.std(x, y, [(1, 0),], lambda x, y, dfdx: dfdx)
        result = PRESSURE_CONVERSION * K_B * T * x * stdev / V
        total = _sq_sum(result, self._baseline.pressure_unc(V, T))
        return np.where(mask, self._unc_multiplier * total, np.nan)


    def heat_capacity(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        result = -K_B * (y**2) * self.f.ddfdyy(x, y)
        total = result + self._baseline.heat_capacity(V, T)
        return np.where(mask, total, np.nan)


    def heat_capacity_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        if self._committee is None:
            return self._baseline.heat_capacity_unc(V, T)
        stdev = self._committee.std(x, y, [(0, 2),],
                                    lambda x, y, ddfdyy: ddfdyy)
        result = -K_B * (y**2) * stdev
        total = _sq_sum(result, self._baseline.heat_capacity_unc(V, T))
        return np.where(mask, self._unc_multiplier * total, np.nan)
    

    def compressibility(self, V, T):
        return 1.0 / self.isothermal_bulk_modulus(V, T)


    def compressibility_unc(self, V, T):
        kappa_T = self.isothermal_bulk_modulus(V, T)
        kappa_T_unc = self.isothermal_bulk_modulus_unc(V, T)
        return kappa_T_unc / (kappa_T**2)


    def thermal_pressure_coefficient(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        dfdx, ddfdxy = self.f.eval_derivs(x, y, [(1, 0), (1, 1)])
        numer = x * (dfdx - (y * ddfdxy))
        result = PRESSURE_CONVERSION * K_B * numer / V
        total = result + self._baseline.thermal_pressure_coefficient(V, T)
        return np.where(mask, total, np.nan)


    def thermal_pressure_coefficient_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        if self._committee is None:
            return self._baseline.thermal_pressure_coefficient_unc(V, T)
        stdev = self._committee.std(
            x, y, [(1, 0), (1, 1)],
            lambda x, y, dfdx, ddfdxy: x * (dfdx - (y * ddfdxy)),
        )
        result = PRESSURE_CONVERSION * K_B * stdev / V
        total = _sq_sum(
            result,
            self._baseline.thermal_pressure_coefficient_unc(V, T),
        )
        return np.where(mask, self._unc_multiplier * total, np.nan)


    def thermal_expansion_coefficient(self, V, T):
        return (self.compressibility(V, T)
                * self.thermal_pressure_coefficient(V, T))


    def thermal_expansion_coefficient_unc(self, V, T):
        """Returns the uncertainty of the isobaric thermal expansion
        coefficient `α = (∂V/∂T) / V`, in units of K⁻¹, at the specified
        volume and temperature.
        
        Notes
        -----
        Since the thermal expansion coefficient `α` is not purely linear in
        free energy derivatives, a proper evaluation of the uncertainty in the
        calculated values of `α` would require parameter correlations between
        the baseline and "delta" models to be captured correctly. This,
        however, is not possible in the current implementation.

        Instead, the current implementation estimates the uncertainty of `α`
        from the constituent uncertainties of the compressibility and thermal
        pressure coefficient, assuming that these are uncorrelated. This
        assumption generally (but not always) produces a pessimistic
        overestimate."""
        return _sq_sum(
            (self.compressibility_unc(V, T)
             * self.thermal_pressure_coefficient(V, T)),
            (self.compressibility(V, T)
             * self.thermal_pressure_coefficient_unc(V, T)),
        )


    def isobaric_heat_capacity(self, V, T):
        cv = self.heat_capacity(V, T)
        beta = self.compressibility(V, T)
        gamma = self.thermal_pressure_coefficient(V, T)
        return cv + (V * T * beta * (gamma**2) / PRESSURE_CONVERSION)


    def isobaric_heat_capacity_unc(self, V, T):
        """Returns the uncertainty of the isobaric heat capacity, in units of
        eV/K, at the specified volume and temperature.
        
        Notes
        -----
        Since the isobaric heat capacity is not purely linear in free energy
        derivatives, a proper evaluation of the uncertainty in the calculated
        values of `Cₚ` would require parameter correlations between the
        baseline and "delta" models to be captured correctly. This, however,
        is not possible in the current implementation.

        Instead, the current implementation estimates the uncertainty of `Cₚ`
        from the constituent uncertainties of the isochoric heat capacity,
        compressibility, and thermal pressure coefficient, assuming that these
        are uncorrelated. This assumption generally (but not always) produces
        a pessimistic overestimate."""
        cv_unc = self.heat_capacity_unc(V, T)
        beta = self.compressibility(V, T)
        beta_unc = self.compressibility_unc(V, T)
        gamma = self.thermal_pressure_coefficient(V, T)
        gamma_unc = self.thermal_pressure_coefficient_unc(V, T)
        part2_err = _sq_sum(gamma * beta_unc, 2.0 * beta * gamma_unc)
        part2_err *= V * T * gamma / PRESSURE_CONVERSION
        return _sq_sum(cv_unc, part2_err)
    

    def isothermal_bulk_modulus(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        dfdx, ddfdxx = self.f.eval_derivs(x, y, [(1, 0), (2, 0)])
        numer = ((2. * dfdx) + (x * ddfdxx)) * x
        result = PRESSURE_CONVERSION * K_B * T * numer / V
        total = result + self._baseline.isothermal_bulk_modulus(V, T)
        return np.where(mask, total, np.nan)


    def isothermal_bulk_modulus_unc(self, V, T):
        mask, x, y, V, T = self._mask_and_cast_to_xy(V, T)
        if self._committee is None:
            return self._baseline.isothermal_bulk_modulus_unc(V, T)
        stdev = self._committee.std(
            x, y, [(1, 0), (2, 0)],
            lambda x, y, dfdx, ddfdxx: ((2. * dfdx) + (x * ddfdxx)) * x,
        )
        result = PRESSURE_CONVERSION * K_B * T * stdev / V
        total = _sq_sum(
            result,
            self._baseline.isothermal_bulk_modulus_unc(V, T),
        )
        return np.where(mask, self._unc_multiplier * total, np.nan)
    

    def isentropic_bulk_modulus(self, V, T):
        cv = self.heat_capacity(V, T)
        kappa_T = self.isothermal_bulk_modulus(V, T)
        gamma = self.thermal_pressure_coefficient(V, T)
        return (kappa_T
                + (V * T * (gamma**2) / (cv * PRESSURE_CONVERSION)))


    def isentropic_bulk_modulus_unc(self, V, T):
        """Returns the uncertainty of the isentropic bulk modulus `K =
        -V(∂p/∂V)`, in units of bar, at the specified volume and temperature.
        
        Notes
        -----
        Since the isentropic bulk modulus `K` is not purely linear in free
        energy derivatives, a proper evaluation of the uncertainty in the
        calculated values of `K` would require parameter correlations between
        the baseline and "delta" models to be captured correctly. This,
        however, is not possible in the current implementation.

        Instead, the current implementation estimates the uncertainty of `K`
        from the constituent uncertainties of the isochoric heat capacity,
        compressibility, and thermal pressure coefficient, assuming that these
        are uncorrelated. This assumption generally (but not always) produces
        a pessimistic overestimate."""
        cv = self.heat_capacity(V, T)
        cv_unc = self.heat_capacity_unc(V, T)
        kappa_T_unc = self.isothermal_bulk_modulus_unc(V, T)
        gamma = self.thermal_pressure_coefficient(V, T)
        gamma_unc = self.thermal_pressure_coefficient_unc(V, T)
        part2_err = _sq_sum(2.0 * gamma_unc, gamma * cv_unc / cv)
        part2_err *= V * T * gamma / (cv * PRESSURE_CONVERSION)
        return _sq_sum(kappa_T_unc, part2_err)
    

    def volume_at_p(self, p, T, *, init_guess=None, tol=1.e-12,
                    max_iter=10000):
        V = self._V_ref if init_guess is None else float(init_guess)
        vol_tol = abs(self._V_ref * tol)
        max_value = self._V_ref / abs(tol)
        for _ in range(max_iter):
            beta = self.compressibility(V, T).item()
            delta_p = self.pressure(V, T).item() - p
            if np.isnan(beta) or np.isnan(delta_p):
                return np.nan
            delta_V = V * float(beta * delta_p)
            V += delta_V
            if V < vol_tol:
                return 0.0
            if V > max_value:
                return np.inf
            if abs(delta_V) < vol_tol:
                return float(V)
        return np.nan
    
