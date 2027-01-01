from typing import Any
from ._fes import _FES
from ._typing import RealInput, Array1D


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
        The equation of state `F(V, T)` to derive `G(p, T)` from.
    p_min : float, optional
        Lower-bound pressure to construct `G(p, T)` on, in bar. Defaults to
        0.0.
    p_max : float, optional
        Upper-bound pressure to construct `G(p, T)` on, in bar. Defaults to
        1e+5.
    N_models : int, optional
        Number of internal models for bootstrapping estimation of
        uncertainties. Defaults to 200.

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
        ):
        ...

    def get_params(self, prefix : str = '') -> dict[str, Any]:
        """Returns the internal representation parameters, such that the full
        state of the model can be restored using `load_params(...)`."""
        ...

    def load_params(self, params: dict[str, Any], prefix: str = '') -> None:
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
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the free energy `F = G - pV`, in units of eV, at the
        specified pressure and temperature."""
        ...
        
    def free_energy_unc(
            self,
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the free energy `F = G - pV`, in units
        of eV, at the specified pressure and temperature."""
        ...

    def internal_energy(
            self,
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the internal energy `U = G + TS - pV`, in units of eV, at
        the specified pressure and temperature."""
        ...

    def internal_energy_unc(
            self,
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the internal energy `U = G + TS - pV`,
        in units of eV, at the specified pressure and temperature."""
        ...

    def enthalpy(
            self,
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the enthalpy `H = G + TS`, in units of eV, at the specified
        pressure and temperature."""
        ...

    def enthalpy_unc(
            self,
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the enthalpy `H = G + TS`, in units of
        eV, at the specified pressure and temperature."""
        ...

    def gibbs_free_energy(
            self,
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the Gibbs free energy `G(p, T)`, in units of eV, at the
        specified pressure and temperature."""
        ...
        
    def gibbs_free_energy_unc(
            self,
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the Gibbs free energy `G(p, T)`, in
        units of eV, at the specified pressure and temperature."""
        ...

    def entropy(
            self,
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the entropy `S = -∂G/∂T`, in units of eV/K, at the
        specified pressure and temperature."""
        ...

    def entropy_unc(
            self,
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the entropy `S = -∂G/∂T`, in units of
        eV/K, at the specified pressure and temperature."""
        ...
    
    def volume(
            self,
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the volume `V = ∂G/∂p`, in units of Å³, at the specified
        pressure and temperature."""
        ...
    
    def volume_unc(
            self,
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the volume `V = ∂G/∂p`, in units of Å³,
        at the specified pressure and temperature."""
        ...

    def heat_capacity(
            self,
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the isochoric heat capacity, in units of eV/K, at the
        specified pressure and temperature."""
        ...

    def heat_capacity_unc(
            self,
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the isochoric heat capacity, in units of
        eV/K, at the specified pressure and temperature."""
        ...
    
    def compressibility(
            self,
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the isothermal compressibility `β = -(∂V/∂p) / V`, in units
        of bar⁻¹, at the specified pressure and temperature."""
        ...
    
    def compressibility_unc(
            self,
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the isothermal compressibility `β =
        -(∂V/∂p) / V`, in units of bar⁻¹, at the specified pressure and
        temperature."""
        ...

    def thermal_pressure_coefficient(
            self,
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the isochoric thermal pressure coefficient `γ = ∂p/∂T`, in
        units of bar/K, at the specified pressure and temperature."""
        ...

    def thermal_pressure_coefficient_unc(
            self,
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the isochoric thermal pressure
        coefficient `γ = ∂p/∂T`, in units of bar/K, at the specified pressure
        and temperature."""
        ...

    def thermal_expansion_coefficient(
            self,
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the isobaric thermal expansion coefficient `α = (∂V/∂T)
        / V`, in units of K⁻¹, at the specified pressure and temperature."""
        ...

    def thermal_expansion_coefficient_unc(
            self,
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the isobaric thermal expansion
        coefficient `α = (∂V/∂T) / V`, in units of K⁻¹, at the specified
        pressure and temperature."""
        ...

    def isobaric_heat_capacity(
            self,
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the isobaric heat capacity `C = ∂H/∂T`, in units of eV/K,
        at the specified pressure and temperature."""
        ...

    def isobaric_heat_capacity_unc(
            self,
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the isobaric heat capacity `C = ∂H/∂T`,
        in units of eV/K, at the specified pressure and temperature."""
        ...
    
    def isothermal_bulk_modulus(
            self,
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the isothermal bulk modulus `K = -V(∂p/∂V)`, in units of
        bar, at the specified volume and temperature."""
        ...
    
    def isothermal_bulk_modulus_unc(
            self,
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the isothermal bulk modulus `K =
        -V(∂p/∂V)`, in units of bar, at the specified pressure and
        temperature."""
        ...
    
    def isentropic_bulk_modulus(
            self,
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the isentropic bulk modulus `K = -V(∂p/∂V)`, in units of
        bar, at the specified pressure and temperature."""
        ...
    
    def isentropic_bulk_modulus_unc(
            self,
            p: RealInput,
            T: RealInput,
        ) -> Array1D:
        """Returns the uncertainty of the isentropic bulk modulus `K =
        -V(∂p/∂V)`, in units of bar, at the specified pressure and
        temperature."""
        ...
