# fast-water-EoS
Modelling liquid (and gaseous) water's thermodynamic properties using free energy interpolants. This is achieved by fitting regularized cardinal B-splines to the dimensionless free energy; see `explanation.pdf`.

## How to use

The repository can be installed as a Python package using the following:
```
git clone --depth 1 https://github.com/dwl38/water-EoS.git
pip install ./water-EoS
```

Once installed, the package can be used to build a liquid water Equation of State from the command line:
```
build_equation_of_state <input_file> [-o <output_dir>] [--baseline <baseline_EoS>]
```

where the input file should contain the following thermodynamic data:

- $V$: The volume per particle, in Å³.
- $T$: The temperature, in K.
- $p$: The pressure corresponding to $V$ and $T$, in bar.
- $\delta p$: Uncertainties of $p$, in bar.
- $U$: The internal (total) energy corresponding to $V$ and $T$, in eV.
- $\delta U$: Uncertainties of $U$, in eV.

The input file may also optionally contain the following thermodynamic data:

- $C_V$: The isochoric heat capacity corresponding to $V$ and $T$, in eV/K.
- $\delta C_V$: Uncertainties of $C_V$, in eV/K.
- $\gamma$: The isochoric thermal pressure coefficient corresponding to $V$ and $T$, in bar/K.
- $\delta \gamma$: Uncertainties of $\gamma$, in bar/K.

The input file should be provided in one of the following formats:

- YAML or JSON file. File extension ending in ".yaml", ".yml", or ".json". Should represent a dictionary with all of the fields `V`, `T`, `p`, `p_err`, `U`, and `U_err` present, which should all be lists or otherwise iterables of floats of the same length. The fields `Cv`, `Cv_err`, `gamma`, and `gamma_err` may optionally be present.

- Plaintext DAT file. File extension ending in ".dat" or ".txt". The first two lines will be ignored as comments, and all remaining lines will be interpreted as space-separated values, in the following order:

        # Filename, title, other comments, etc.
        #    V       T       p     p_err     U     U_err    Cv    Cv_err   gamma  gamma_err
          xxxxxxx xxxxxxx xxxxxxx xxxxxxx xxxxxxx xxxxxxx xxxxxxx xxxxxxx xxxxxxx xxxxxxx
          xxxxxxx xxxxxxx xxxxxxx xxxxxxx xxxxxxx xxxxxxx xxxxxxx xxxxxxx xxxxxxx xxxxxxx
            ...     ...     ...     ...     ...     ...     ...     ...     ...     ...

  where the final four columns are optional. Note that the data fields are positional, i.e. the first column is always interpreted as volume and the second column as temperature etc. regardless of what the header says!

- Numpy archive. File extension ending in ".npz". Should contain the fields `V`, `T`, `p`, `p_err`, `U`, and `U_err`, which are all expected to be 1D ndarrays of floats of the same shape. The fields `Cv`, `Cv_err`, `gamma`, and `gamma_err` may optionally be present.

The command line script then writes a folder called "EoS" within the working directory (unless otherwise specified by the `-o` argument), which contains plots of the fitted Equation of State, as well as a "EoS.npz" file. This file can be loaded using the `FreeEnergySurface` object:
```
from fast_water_EoS.free_energy_surface import FreeEnergySurface

fes = FreeEnergySurface()
fes.load_from_file('EoS.npz')
```

after which thermodynamic properties can be calculated using `FreeEnergySurface`'s methods, e.g. for your own custom analysis/plotting scripts.

## Other functionalities

The package also includes helper functions, for post-processing time series data from molecular dynamics simulations, in `fast_water_EoS.stats`; these may be called from e.g. custom analysis scripts.

Additionally, the following scripts are also available from the command line:

- `suggest_new_state` finds the state of highest uncertainty within a fitted model's data, which is a good suggestion for the next new state to be target with additional simulations

- `plot_EoS_with_data` recreates similar plots as the `build_equation_of_state` script, but using data-rescaled bounds (rather than fixed presets) for better comparison.

## Changelog

```
v0.7.0: Implementation of GibbsFreeEnergySurface, in preparation for future
work on multiphase EoSs; also some optimizations for conciseness across CLI
scripts (particularly `build_equation_of_state` and `plot_EoS_with_data`) and
also internal modules (such as FreeEnergySurface and DeltaFreeEnergySurface).

v0.6.0: Major optimizations involving numba JIT kernels for fast B-spline
evaluation, and improved type hinting

v0.5.2a0: Bug fix

v0.5.2: [BREAKING CHANGE] New standardization of EoS files, and merged
`build_delta_EoS` into a new optional parameter for `build_equation_of_state`

v0.5.1: `suggest_new_state`, `plot_EoS_with_data`, and `build_delta_EoS` now
accept DeltaFreeEnergySurface files

v0.5.0: Implementation of DeltaFreeEnergySurface and `build_delta_EoS`

v0.4.1: Implementation of ObservableSurface and IAPWSViscosity

v0.4.0a0: Emergency bug fix

v0.4.0: Major change in backend:
    - Removed support for "polynomial" fitting
    - Uncertainty estimate now based on ensemble of fitting functions (derived
    directly from parameter covariances) rather than ensemble of fitted models
    - B-splines can now support arbitrary knot spacings, and optionally can
    enable automatic knot refinement during fitting
    - FreeEnergySurface can be additionally fitted to thermal pressure
    coefficient data
    - FreeEnergySurface now saved as a `.npz` file instead of a `.yaml` file
    - `plot_EoS_with_data` script refined slightly

v0.3.0: FreeEnergySurface now uses a variable reference volume/temperature,
which is set from the centre-of-mass of the provided fitting data, rather than
being fixed on water's critical point; furthermore, partitioning of the input
space now has an upper limit of 10 intervals in either axis. The ensemble of
models for uncertainty is also now based on parametric bootstrapping, rather
than smooth bootstrapping.

v0.2.2a0: Changes to `stats` module:
    - Definition of statistical inefficiency switched from truncation at first
    zero (as recommended by Chodera et al. 2007), to truncation at first
    running subsequence of small values (as recommended by Politis and White
    2004), in order to be more robust against fast fluctuations.
    - Error estimation for sample mean of correlated data switched from
    analytical calculation of statistical inefficiency as described above, to
    moving block bootstrap (see Künsch 1989) over an automatic block size (see
    Politis and White 2004), which asymptotically guarantees a minimal
    error-of-error.

v1.2.2 -> v0.2.2: Versioning backslide (not ready for release!)

v1.2.2: Minor improvements in numerical stability by subtracting large
energy offsets

v1.2.1: Minor optimization using runtime modular construction of methods

v1.2.0: Added the `plot_EoS_with_data` script; also added an option to
`FreeEnergySurface` for non-lazy evaluation

v1.1.0: [BREAKING CHANGE] Added functionality to `FreeEnergySurface`, which
now has an "extrapolate" option; when extrapolation is disabled (default), the
model reports NaNs for inputs outside of the provided data's convex hull.
Models fitted using earlier versions are not compatible.

v1.0.1: Improved fit stability by *not* double-/triple-counting provided data
points; also added ability to plot provided heat capacity data in
`build_equation_of_state`

v1.0.0: Initial version
```
