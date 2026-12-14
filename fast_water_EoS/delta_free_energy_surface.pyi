"""
Constructs a new free energy surface `F(V, T)`, in terms of volume `V` and
temperature `T`, as a perturbative model above some known baseline.
"""

import numpy as np
from typing import Any, Literal
from numpy._typing import _AnyShape
from .free_energy_surface import FreeEnergySurface


class DeltaFreeEnergySurface:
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

    def __init__(
            self,
            baseline: FreeEnergySurface | Literal['iapws', 'gerg'] = None,
            N_models: int = 200,
        ):
        ...
    

    def fit_to_data(
            self,
            V: np.ndarray[tuple[int], np.dtype[float]],
            T: np.ndarray[tuple[int], np.dtype[float]],
            p: np.ndarray[tuple[int], np.dtype[float]],
            p_err: np.ndarray[tuple[int], np.dtype[float]],
            U: np.ndarray[tuple[int], np.dtype[float]],
            U_err: np.ndarray[tuple[int], np.dtype[float]],
            Cv: np.ndarray[tuple[int], np.dtype[float]] = np.nan,
            Cv_err: np.ndarray[tuple[int], np.dtype[float]] = np.nan,
            gamma: np.ndarray[tuple[int], np.dtype[float]] = np.nan,
            gamma_err: np.ndarray[tuple[int], np.dtype[float]] = np.nan,
        ) -> None:
        """Fits the "delta" free energy surface to a set of known values.

        Parameters
        ----------
        V : array_like of shape (N_data,)
            Volumes, in Å³.
        T : array_like of shape (N_data,)
            Temperatures, in K.
        p : array_like of shape (N_data,)
            Pressures corresponding to the provided volumes and temperatures,
            in bar.
        p_err : array_like of shape (N_data,)
            Uncertainties of pressures corresponding to the provided volumes
            and temperatures, in bar.
        U : array_like of shape (N_data,)
            Internal (total) energies corresponding to the provided volumes
            and temperatures, in eV.
        U_err : array_like of shape (N_data,)
            Uncertainties of internal (total) energies corresponding to the
            provided temperatures and volumes, in eV.
        Cv : array_like of shape (N_data,), optional
            Isochoric heat capacities corresponding to the provided volumes
            and temperatures, in eV/K. Not necessary for fitting, but improves
            model curvature when provided.
        Cv_err : array_like of shape (N_data,), optional
            Uncertainties of isochoric heat capacities corresponding to the
            provided volumes and temperatures, in eV/K. Must be provided if
            `Cv` is provided.
        gamma : array_like of shape (N_data,), optional
            Isochoric thermal pressure coefficients corresponding to the
            provided volumes and temperatures, in bar/K. Not necessary for
            fitting, but improves model curvature when provided.
        gamma_err : array_like of shape (N_data,), optional
            Uncertainties of isochoric thermal pressure coefficients
            corresponding to the provided volumes and temperatures, in bar/K.
            Must be provided if `gamma` is provided.
        """
        ...

    
    def get_params(self, prefix : str = '') -> dict[str, Any]:
        """Returns the internal representation parameters, such that the full
        state of the model can be restored using `load_params(...)`."""
        ...


    def load_params(self, params, prefix: str = '') -> None:
        """Loads the internal representation parameters, such that the full
        state of the model can be restored from the object returned by
        `get_params()`."""
        ...


    def load_from_file(self, file):
        """Loads this free energy surface from a numpy archive (.npz) file.

        Parameters
        ----------
        file : file-like object, string, or pathlib.Path
            The file to load from.
        """
        ...


    def save_to_file(self, file):
        """Saves this free energy surface to a numpy archive (.npz) file.

        Parameters
        ----------
        file : file, str, or pathlib.Path
            The file to save to.
        """
        ...


    def free_energy(
            self,
            V: np.ndarray[_AnyShape, np.dtype[float]] | float,
            T: np.ndarray[_AnyShape, np.dtype[float]] | float,
        ) -> np.ndarray[_AnyShape, np.dtype[float]]:
        """Returns the free energy `F(V, T)`, in units of eV, at the specified
        volume and temperature.
        
        Note that the absolute value of free energy is meaningless, as the
        underlying partition function is arbitrary up to a multiplicative
        constant; only differences in free energies are meaningful."""
        ...
        

    def free_energy_unc(
            self,
            V: np.ndarray[_AnyShape, np.dtype[float]] | float,
            T: np.ndarray[_AnyShape, np.dtype[float]] | float,
        ) -> np.ndarray[_AnyShape, np.dtype[float]]:
        """Returns the uncertainty of the free energy `F(V, T)`, in units of
        eV, at the specified volume and temperature.
        
        Note that the absolute value of free energy is meaningless, as the
        underlying partition function is arbitrary up to a multiplicative
        constant; only differences in free energies are meaningful."""
        ...


    def internal_energy(
            self,
            V: np.ndarray[_AnyShape, np.dtype[float]] | float,
            T: np.ndarray[_AnyShape, np.dtype[float]] | float,
        ) -> np.ndarray[_AnyShape, np.dtype[float]]:
        """Returns the internal energy `U = F + TS`, in units of eV, at the
        specified volume and temperature."""
        ...


    def internal_energy_unc(
            self,
            V: np.ndarray[_AnyShape, np.dtype[float]] | float,
            T: np.ndarray[_AnyShape, np.dtype[float]] | float,
        ) -> np.ndarray[_AnyShape, np.dtype[float]]:
        """Returns the uncertainty of the internal energy `U = F + TS`, in
        units of eV, at the specified volume and temperature."""
        ...


    def entropy(
            self,
            V: np.ndarray[_AnyShape, np.dtype[float]] | float,
            T: np.ndarray[_AnyShape, np.dtype[float]] | float,
        ) -> np.ndarray[_AnyShape, np.dtype[float]]:
        """Returns the entropy `S = -∂F/∂T`, in units of eV/K, at the
        specified volume and temperature.
        
        Note that the absolute value of entropy is meaningless, as the
        underlying partition function is arbitrary up to a multiplicative
        constant; only differences in entropies are meaningful."""
        ...


    def entropy_unc(
            self,
            V: np.ndarray[_AnyShape, np.dtype[float]] | float,
            T: np.ndarray[_AnyShape, np.dtype[float]] | float,
        ) -> np.ndarray[_AnyShape, np.dtype[float]]:
        """Returns the uncertainty of the entropy `S = -∂F/∂T`, in units of
        eV/K, at the specified volume and temperature.
        
        Note that the absolute value of entropy is meaningless, as the
        underlying partition function is arbitrary up to a multiplicative
        constant; only differences in entropies are meaningful."""
        ...
    

    def pressure(
            self,
            V: np.ndarray[_AnyShape, np.dtype[float]] | float,
            T: np.ndarray[_AnyShape, np.dtype[float]] | float,
        ) -> np.ndarray[_AnyShape, np.dtype[float]]:
        """Returns the pressure `p = -∂F/∂V`, in units of bar, at the
        specified volume and temperature."""
        ...
    

    def pressure_unc(
            self,
            V: np.ndarray[_AnyShape, np.dtype[float]] | float,
            T: np.ndarray[_AnyShape, np.dtype[float]] | float,
        ) -> np.ndarray[_AnyShape, np.dtype[float]]:
        """Returns the uncertainty of the pressure `p = -∂F/∂V`, in units of
        bar, at the specified volume and temperature."""
        ...


    def heat_capacity(
            self,
            V: np.ndarray[_AnyShape, np.dtype[float]] | float,
            T: np.ndarray[_AnyShape, np.dtype[float]] | float,
        ) -> np.ndarray[_AnyShape, np.dtype[float]]:
        """Returns the isochoric heat capacity `C = ∂U/∂T`, in units of eV/K,
        at the specified volume and temperature."""
        ...


    def heat_capacity_unc(
            self,
            V: np.ndarray[_AnyShape, np.dtype[float]] | float,
            T: np.ndarray[_AnyShape, np.dtype[float]] | float,
        ) -> np.ndarray[_AnyShape, np.dtype[float]]:
        """Returns the uncertainty of the isochoric heat capacity `C = ∂U/∂T`,
        in units of eV/K, at the specified volume and temperature."""
        ...
    

    def compressibility(
            self,
            V: np.ndarray[_AnyShape, np.dtype[float]] | float,
            T: np.ndarray[_AnyShape, np.dtype[float]] | float,
        ) -> np.ndarray[_AnyShape, np.dtype[float]]:
        """Returns the isothermal compressibility `β = -(∂V/∂p) / V`, in units
        of bar⁻¹, at the specified volume and temperature."""
        ...
    

    def compressibility_unc(
            self,
            V: np.ndarray[_AnyShape, np.dtype[float]] | float,
            T: np.ndarray[_AnyShape, np.dtype[float]] | float,
        ) -> np.ndarray[_AnyShape, np.dtype[float]]:
        """Returns the uncertainty of the isothermal compressibility `β =
        -(∂V/∂p) / V`, in units of bar⁻¹, at the specified volume and
        temperature."""
        ...


    def thermal_pressure_coefficient(
            self,
            V: np.ndarray[_AnyShape, np.dtype[float]] | float,
            T: np.ndarray[_AnyShape, np.dtype[float]] | float,
        ) -> np.ndarray[_AnyShape, np.dtype[float]]:
        """Returns the isochoric thermal pressure coefficient `γ = ∂p/∂T`, in
        units of bar/K, at the specified volume and temperature."""
        ...


    def thermal_pressure_coefficient_unc(
            self,
            V: np.ndarray[_AnyShape, np.dtype[float]] | float,
            T: np.ndarray[_AnyShape, np.dtype[float]] | float,
        ) -> np.ndarray[_AnyShape, np.dtype[float]]:
        """Returns the uncertainty of the isochoric thermal pressure
        coefficient `γ = ∂p/∂T`, in units of bar/K, at the specified volume
        and temperature."""
        ...


    def thermal_expansion_coefficient(
            self,
            V: np.ndarray[_AnyShape, np.dtype[float]] | float,
            T: np.ndarray[_AnyShape, np.dtype[float]] | float,
        ) -> np.ndarray[_AnyShape, np.dtype[float]]:
        """Returns the isobaric thermal expansion coefficient `α = (∂V/∂T)
        / V`, in units of K⁻¹, at the specified volume and temperature."""
        ...


    def thermal_expansion_coefficient_unc(
            self,
            V: np.ndarray[_AnyShape, np.dtype[float]] | float,
            T: np.ndarray[_AnyShape, np.dtype[float]] | float,
        ) -> np.ndarray[_AnyShape, np.dtype[float]]:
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
        ...


    def isobaric_heat_capacity(
            self,
            V: np.ndarray[_AnyShape, np.dtype[float]] | float,
            T: np.ndarray[_AnyShape, np.dtype[float]] | float,
        ) -> np.ndarray[_AnyShape, np.dtype[float]]:
        """Returns the isobaric heat capacity, in units of eV/K, at the
        specified volume and temperature."""
        ...


    def isobaric_heat_capacity_unc(
            self,
            V: np.ndarray[_AnyShape, np.dtype[float]] | float,
            T: np.ndarray[_AnyShape, np.dtype[float]] | float,
        ) -> np.ndarray[_AnyShape, np.dtype[float]]:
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
        ...
    

    def isothermal_bulk_modulus(
            self,
            V: np.ndarray[_AnyShape, np.dtype[float]] | float,
            T: np.ndarray[_AnyShape, np.dtype[float]] | float,
        ) -> np.ndarray[_AnyShape, np.dtype[float]]:
        """Returns the isothermal bulk modulus `K = -V(∂p/∂V)`, in units of
        bar, at the specified volume and temperature."""
        ...
    

    def isothermal_bulk_modulus_unc(
            self,
            V: np.ndarray[_AnyShape, np.dtype[float]] | float,
            T: np.ndarray[_AnyShape, np.dtype[float]] | float,
        ) -> np.ndarray[_AnyShape, np.dtype[float]]:
        """Returns the uncertainty of the isothermal bulk modulus `K =
        -V(∂p/∂V)`, in units of bar, at the specified volume and temperature.
        """
        ...
    

    def isentropic_bulk_modulus(
            self,
            V: np.ndarray[_AnyShape, np.dtype[float]] | float,
            T: np.ndarray[_AnyShape, np.dtype[float]] | float,
        ) -> np.ndarray[_AnyShape, np.dtype[float]]:
        """Returns the isentropic bulk modulus `K = -V(∂p/∂V)`, in units of
        bar, at the specified volume and temperature."""
        ...
    

    def isentropic_bulk_modulus_unc(
            self,
            V: np.ndarray[_AnyShape, np.dtype[float]] | float,
            T: np.ndarray[_AnyShape, np.dtype[float]] | float,
        ) -> np.ndarray[_AnyShape, np.dtype[float]]:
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
        ...
    

    def volume_at_p(
        self,
        p: float,
        T: float,
        *,
        init_guess : float = None,
        tol : float = 1.e-12,
        max_iter : int = 10000,
    ) -> float:
        """Returns the volume V at which the pressure `p(V, T)` is equal to
        the specified value.

        Parameters
        ----------
        p : float
            Pressure, in bar.
        T : float
            Temperature, in K.
        init_guess : float, optional
            Initial guess for the volume, in Å³.
        tol : float, optional
            Tolerance for the root-finding algorithm.
        max_iter : int, optional
            Maximum number of iterations for the root-finding algorithm.
        
        Returns
        -------
        V : float
            Volume, in Å³. Will default to NaN if no root is found.

        Notes
        -----
        Once the volume is found, the corresponding uncertainty can be
        estimated from the pressure uncertainty and compressibility, e.g.:
        >>> vol = fes.volume_at_p(p, T)
        >>> p_unc = fes.pressure_unc(vol, T)
        >>> compressibility = fes.compressibility(vol, T)
        >>> vol_unc = abs(vol * compressibility * p_unc)
        """
        ...
