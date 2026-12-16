"""
Interface for a generic free energy surface `F(V, T)`.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Any
from ._typing import RealInput, Array1D


class _FES(ABC):
    """Represents a free energy surface `F(V, T)`, from which thermodynamic
    observables can be evaluated."""
    
    @abstractmethod
    def fit_to_data(
            self,
            V: RealInput,
            T: RealInput,
            p: RealInput,
            p_err: RealInput,
            U: RealInput,
            U_err: RealInput,
            Cv: RealInput = np.nan,
            Cv_err: RealInput = np.nan,
            gamma: RealInput = np.nan,
            gamma_err: RealInput = np.nan,
        ) -> None:
        """Fits this free energy surface to a set of known values.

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

    @abstractmethod
    def get_params(self, prefix : str = '') -> dict[str, Any]:
        """Returns the internal representation parameters, such that the full
        state of the model can be restored using `load_params(...)`."""
        ...

    @abstractmethod
    def load_params(self, params: dict[str, Any], prefix: str = '') -> None:
        """Loads the internal representation parameters, such that the full
        state of the model can be restored from the object returned by
        `get_params()`."""
        ...

    @abstractmethod
    def load_from_file(self, file):
        """Loads this free energy surface from a numpy archive (.npz) file.

        Parameters
        ----------
        file : file-like object, string, or pathlib.Path
            The file to load from.
        """
        ...

    @abstractmethod
    def save_to_file(self, file):
        """Saves this free energy surface to a numpy archive (.npz) file.

        Parameters
        ----------
        file : file, str, or pathlib.Path
            The file to save to.
        """
        ...

    @abstractmethod
    def free_energy(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the free energy `F(V, T)`, in units of eV, at the specified
        volume and temperature.
        
        Note that the absolute value of free energy is meaningless, as the
        underlying partition function is arbitrary up to a multiplicative
        constant; only differences in free energies are meaningful."""
        ...
        
    @abstractmethod
    def free_energy_unc(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the free energy `F(V, T)`, in units of
        eV, at the specified volume and temperature.
        
        Note that the absolute value of free energy is meaningless, as the
        underlying partition function is arbitrary up to a multiplicative
        constant; only differences in free energies are meaningful."""
        ...

    @abstractmethod
    def internal_energy(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the internal energy `U = F + TS`, in units of eV, at the
        specified volume and temperature."""
        ...

    @abstractmethod
    def internal_energy_unc(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the internal energy `U = F + TS`, in
        units of eV, at the specified volume and temperature."""
        ...

    @abstractmethod
    def enthalpy(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the enthalpy `H = F + TS + pV`, in units of eV, at the
        specified volume and temperature."""
        ...

    @abstractmethod
    def enthalpy_unc(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the enthalpy `H = F + TS + pV`, in
        units of eV, at the specified volume and temperature."""
        ...

    @abstractmethod
    def gibbs_free_energy(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the Gibbs free energy `G = F + pV`, in units of eV, at the
        specified volume and temperature."""
        ...
        
    @abstractmethod
    def gibbs_free_energy_unc(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the Gibbs free energy `G = F + pV`, in
        units of eV, at the specified volume and temperature."""
        ...

    @abstractmethod
    def entropy(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the entropy `S = -∂F/∂T`, in units of eV/K, at the
        specified volume and temperature.
        
        Note that the absolute value of entropy is meaningless, as the
        underlying partition function is arbitrary up to a multiplicative
        constant; only differences in entropies are meaningful."""
        ...

    @abstractmethod
    def entropy_unc(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the entropy `S = -∂F/∂T`, in units of
        eV/K, at the specified volume and temperature.
        
        Note that the absolute value of entropy is meaningless, as the
        underlying partition function is arbitrary up to a multiplicative
        constant; only differences in entropies are meaningful."""
        ...
    
    @abstractmethod
    def pressure(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the pressure `p = -∂F/∂V`, in units of bar, at the
        specified volume and temperature."""
        ...
    
    @abstractmethod
    def pressure_unc(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the pressure `p = -∂F/∂V`, in units of
        bar, at the specified volume and temperature."""
        ...

    @abstractmethod
    def heat_capacity(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the isochoric heat capacity `C = ∂U/∂T`, in units of eV/K,
        at the specified volume and temperature."""
        ...

    @abstractmethod
    def heat_capacity_unc(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the isochoric heat capacity `C = ∂U/∂T`,
        in units of eV/K, at the specified volume and temperature."""
        ...
    
    @abstractmethod
    def compressibility(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the isothermal compressibility `β = -(∂V/∂p) / V`, in units
        of bar⁻¹, at the specified volume and temperature."""
        ...
    
    @abstractmethod
    def compressibility_unc(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the isothermal compressibility `β =
        -(∂V/∂p) / V`, in units of bar⁻¹, at the specified volume and
        temperature."""
        ...

    @abstractmethod
    def thermal_pressure_coefficient(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the isochoric thermal pressure coefficient `γ = ∂p/∂T`, in
        units of bar/K, at the specified volume and temperature."""
        ...

    @abstractmethod
    def thermal_pressure_coefficient_unc(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the isochoric thermal pressure
        coefficient `γ = ∂p/∂T`, in units of bar/K, at the specified volume
        and temperature."""
        ...

    @abstractmethod
    def thermal_expansion_coefficient(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the isobaric thermal expansion coefficient `α = (∂V/∂T)
        / V`, in units of K⁻¹, at the specified volume and temperature."""
        ...

    @abstractmethod
    def thermal_expansion_coefficient_unc(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the isobaric thermal expansion
        coefficient `α = (∂V/∂T) / V`, in units of K⁻¹, at the specified
        volume and temperature."""
        ...

    @abstractmethod
    def isobaric_heat_capacity(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the isobaric heat capacity, in units of eV/K, at the
        specified volume and temperature."""
        ...

    @abstractmethod
    def isobaric_heat_capacity_unc(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the isobaric heat capacity, in units of
        eV/K, at the specified volume and temperature."""
        ...
    
    @abstractmethod
    def isothermal_bulk_modulus(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the isothermal bulk modulus `K = -V(∂p/∂V)`, in units of
        bar, at the specified volume and temperature."""
        ...
    
    @abstractmethod
    def isothermal_bulk_modulus_unc(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the isothermal bulk modulus `K =
        -V(∂p/∂V)`, in units of bar, at the specified volume and temperature.
        """
        ...
    
    @abstractmethod
    def isentropic_bulk_modulus(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the isentropic bulk modulus `K = -V(∂p/∂V)`, in units of
        bar, at the specified volume and temperature."""
        ...
    
    @abstractmethod
    def isentropic_bulk_modulus_unc(
            self,
            V: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the isentropic bulk modulus `K =
        -V(∂p/∂V)`, in units of bar, at the specified volume and temperature.
        """
        ...
    
    @abstractmethod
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
