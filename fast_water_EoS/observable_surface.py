"""
Constructs a smooth surface `O(V, T)` in terms of volume `V` and temperature
`T` for a generic observable `O`, from a series of unbiased NVT simulations at
varying thermodynamic state points.
"""

import numpy as np
from scipy.spatial import Delaunay, QhullError
from .func import FITTING_TAGS
from .func.bspline import BSpline
from .misc import broadcast_and_flatten, geom_mean


class ObservableSurface:
    """Represents a smooth surface `O(V, T)` for a generic observable `O` in
    the canonical ensemble. The fit is performed as a function of reduced
    density and reduced inverse temperature:
    ```
    x  =  V₀ / V ,
    y  =  T₀ / T ,
    ```

    where `V₀`  and `T₀` are arbitrary reference volumes and temperatures
    respectively. The model `O(x, y)` is then fitted using 3rd-order
    regularized B-splines.

    This object is intended to construct models for transport coefficients
    (e.g. diffusivity, viscosity, ...), which cannot otherwise be derived from
    the Helmholtz free energy modelled by `FreeEnergySurface`.

    Parameters
    ----------
    N_models : int, optional
        Number of internal models for bootstrapping estimation of flexible
        model uncertainties. This parameter is ignored for fixed presets.
        Defaults to 200.
    """

    def __init__(self, N_models=200):
        self.f = None
        self._N_models = int(N_models)
        self._V_ref = np.nan
        self._T_ref = np.nan
        self._committee = None
        self._unc_multiplier = 1.0
        self._convex_hull_eqns = None
    

    def fit_to_data(self, V, T, obs, obs_err):
        """Fits this surface to a set of known values.

        Parameters
        ----------
        V : array_like of shape (N_data,)
            Volumes, in Å³.
        T : array_like of shape (N_data,)
            Temperatures, in K.
        obs : array_like of shape (N_data,)
            Known values of the target observable, corresponding to the
            provided volumes and temperatures, in any consistent set of units
        obs_err : array_like of shape (N_data,)
            Uncertainties corresponding to `obs`, in the same units
        """

        V, T, obs, obs_err = broadcast_and_flatten(V, T, obs, obs_err)

        self._V_ref = float(min(2.0 * np.min(V), 1.0 / np.mean(1.0 / V)))
        self._T_ref = float(min(2.0 * np.min(T), 1.0 / np.mean(1.0 / T)))

        x = self._V_ref / V
        y = self._T_ref / T

        try:
            points = np.column_stack([x, y])
            triangulation = Delaunay(points)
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
            self._convex_hull_eqns = None

        self.f = BSpline(order=3)
        self.f.fit(x, y, obs, obs_err, FITTING_TAGS['f'])

        if self._N_models > 0:
            rng = np.random.default_rng()
            self._committee = list()
            for _ in range(self._N_models):
                self._committee.append(self.f.get_bootstrap_model(rng))
            self._unc_multiplier = 1.0
            unc_ratios = obs_err / self.unc(V, T)
            self._unc_multiplier = max(geom_mean(unc_ratios), 1.0)
        else:
            self._committee = None
            self._unc_multiplier = 1.0


    def get_params(self, prefix=''):
        """Returns the internal representation parameters, such that the full
        state of the model can be restored using `load_params(...)`."""
        params = {
            prefix + 'object_type': 'ObservableSurface',
            prefix + 'N_models': int(self._N_models),
            prefix + 'V_ref': float(self._V_ref),
            prefix + 'T_ref': float(self._T_ref),
            prefix + 'unc_multiplier': float(self._unc_multiplier),
        }
        if self._convex_hull_eqns is not None:
            params[prefix + 'convex_hull_eqns'] = self._convex_hull_eqns
        if self.f is not None:
            params.update(self.f.get_params(prefix + 'f_'))
        return params
    

    def load_params(self, params, prefix=''):
        """Loads the internal representation parameters, such that the full
        state of the model can be restored from the object returned by
        `get_params()`."""
        self._N_models = int(params[prefix + 'N_models'])
        self._V_ref = float(params[prefix + 'V_ref'])
        self._T_ref = float(params[prefix + 'T_ref'])
        self._unc_multiplier = float(params[prefix + 'unc_multiplier'])
        if (prefix + 'convex_hull_eqns') in params:
            self._convex_hull_eqns = params[prefix + 'convex_hull_eqns']
        else:
            self._convex_hull_eqns = None
        if (prefix + 'f_px') in params:
            self.f = BSpline(order=3)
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


    def load_from_file(self, file):
        """Loads this free energy surface from a numpy archive (.npz) file.

        Parameters
        ----------
        file : file-like object, string, or pathlib.Path
            The file to load from.
        """
        loaded = np.load(file)
        if 'object_type' not in loaded:
            raise IOError('Invalid file!')
        elif loaded['object_type'] != 'ObservableSurface':
            raise IOError('Wrong file type!')
        self.load_params(loaded)
        loaded.close()


    def save_to_file(self, file):
        """Saves this free energy surface to a numpy archive (.npz) file.

        Parameters
        ----------
        file : file, str, or pathlib.Path
            The file to save to.
        """
        np.savez_compressed(file, **self.get_params())


    def _mask_and_cast_to_xy(self, V, T):
        V, T = broadcast_and_flatten(V, T)
        x, y = self._V_ref / V, self._T_ref / T
        if self._convex_hull_eqns is None:
            return np.full_like(x, True), x, y
        points = np.column_stack([x, y])
        signed_dist = ((points @ self._convex_hull_eqns[:,:-1].T)
                       + self._convex_hull_eqns[:,-1])
        return np.all(signed_dist < 1.0e-12, axis=1), x, y


    def __call__(self, V, T):
        """Returns the observable `O(V, T)` at the specified volume and
        temperature. The output is always returned as a 1D ndarray, regardless
        of the inputs' shapes. Input points lying outside of the convex hull
        of the fitting data will return NaN."""
        mask, x, y = self._mask_and_cast_to_xy(V, T)
        result = self.f.f(x, y)
        return np.where(mask, result, np.nan)


    def unc(self, V, T):
        """Returns the uncertainty of the observable `O(V, T)` at the
        specified volume and temperature. The output is always returned as a
        1D ndarray, regardless of the inputs' shapes. Input points lying
        outside of the convex hull of the fitting data will return NaN."""
        mask, x, y = self._mask_and_cast_to_xy(V, T)
        if self._committee is None:
            return np.zeros_like(x)
        query = [model.f(x, y) for model in self._committee]
        stdev = self._unc_multiplier * np.std(query, axis=0)
        return np.where(mask, np.abs(stdev), np.nan)


    def vol_gradient(self, V, T):
        """Returns the volume gradient of the observable `dO/dV` at the
        specified volume and temperature. The output is always returned as a
        1D ndarray, regardless of the inputs' shapes. Input points lying
        outside of the convex hull of the fitting data will return NaN."""
        mask, x, y = self._mask_and_cast_to_xy(V, T)
        result = -(x**2) * self.f.dfdx(x, y) / self._V_ref
        return np.where(mask, result, np.nan)


    def temp_gradient(self, V, T):
        """Returns the temperature gradient of the observable `dO/dT` at the
        specified volume and temperature. The output is always returned as a
        1D ndarray, regardless of the inputs' shapes. Input points lying
        outside of the convex hull of the fitting data will return NaN."""
        mask, x, y = self._mask_and_cast_to_xy(V, T)
        result = -(y**2) * self.f.dfdy(x, y) / self._T_ref
        return np.where(mask, result, np.nan)
    
