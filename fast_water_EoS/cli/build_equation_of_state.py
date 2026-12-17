#! /usr/bin/env python

_PROG_DESC_HEADER = '''
==============================================================================
 This program takes in a sequence of canonical-ensemble thermodynamic data for
 liquid water (which may be generated from Molecular Dynamics or Monte Carlo
 simulations), and constructs an Equation of State for self-consistent
 interpolation of thermodynamic properties at unseen state points. Use as:

 >    python build_equation_of_state.py <input_file> [-o <output_dir>]
          [--baseline <baseline_EoS>]

 All plots will be saved to an output directory (specified by the -o option),
 which defaults to "EoS" within the parent directory that this program is
 executed from. The resulting FreeEnergySurface object is also saved to the
 output directory, allowing the fitted Equation of State to be reused easily.

 To be specific, the Equation of State is modelled in terms of the Helmholtz
 free energy as a function of volume per particle and temperature `F(V, T)`,
 which is internally expressed in terms of a nondimensionalized function
 `F(V, T) = kB * T * f(x, y)` where `x` is the reduced density and `y` is the
 reduced inverse temperature. The nondimensionalized function `f(x, y)` is
 then fitted using a flexible, regularized, local interpolation method.

 The input file should contain the following thermodynamic data:

  - V:     The volume per particle, in Å³.
  - T:     The temperature, in K.
  - p:     The pressure corresponding to V and T, in bar.
  - p_err: Uncertainties of p, in bar.
  - U:     The internal (total) energy corresponding to V and T, in eV.
  - U_err: Uncertainties of U, in eV.

 The input file may also optionally contain the following thermodynamic data:

  - Cv:        The isochoric heat capacity corresponding to V and T, in eV/K.
  - Cv_err:    Uncertainties of Cv, in eV/K.
  - gamma:     The isochoric thermal pressure coefficient corresponding to V
               and T, in bar/K.
  - gamma_err: Uncertainties of gamma, in bar/K.

 The input file should be provided in one of the following formats:

  - YAML or JSON file. File extension ending in ".yaml", ".yml", or ".json".
    Should represent a dictionary with all of the fields "V", "T", "p",
    "p_err", "U", and "U_err" present, which should all be lists or otherwise
    iterables of floats of the same length. The fields "Cv", "Cv_err",
    "gamma", and "gamma_err" may optionally be present.

  - Plaintext DAT file. File extension ending in ".dat" or ".txt". The first
    two lines will be ignored as comments, and all remaining lines will be
    interpreted as space-separated values, in the following order:

    >>> # Filename, title, other comments, etc.
    >>> #   V     T     p   p_err   U   U_err  Cv  Cv_err gamma gamma_err
    >>>   xxxxx xxxxx xxxxx xxxxx xxxxx xxxxx xxxxx xxxxx xxxxx xxxxx
    >>>   xxxxx xxxxx xxxxx xxxxx xxxxx xxxxx xxxxx xxxxx xxxxx xxxxx
    >>>    ...   ...   ...   ...   ...   ...   ...   ...   ...   ...

    where the final four columns are optional. Note that the data fields are
    positional, i.e. the first column is always interpreted as volume and the
    second column as temperature etc. regardless of what the header says!

  - Numpy archive. File extension ending in ".npz". Should contain the fields
    "V", "T", "p", "p_err", "U", and "U_err", which are all expected to be 1D
    ndarrays of floats of the same shape. The fields "Cv", "Cv_err", "gamma",
    and "gamma_err" may optionally be present.

 By default, the standard Equation of State model for `f(x, y)` is expressed
 as a sum of two parts `f(x, y) = f₁(x, y) + f₂(x, y)`, with the first part
 `f₁` being the rigid triatomic ideal gas contribution `ln x + 3 ln y`, and
 the second part `f₂` being the flexible residual part which is fitted using
 4th-order regularized B-splines. This is encoded within the FreeEnergySurface
 interface, and a copy of the object is saved to the "EoS.npz" file within the
 output directory.

 The optional --baseline parameter specifies that a different, possibly more
 complex, baseline should be used for `f₁` instead. This baseline should be
 specified either using the string literals "iapws" or "gerg", corresponding
 to the IAPWS-95 and GERG-2008 wide-state experimentally-fitted reference
 Equations of State respectively; or, it can be a path to a .npz file,
 representing a pre-fitted FreeEnergySurface or DeltaFreeEnergySurface object
 created using this script. The result is that this script will instead create
 a DeltaFreeEnergySurface object, and save it to the "delta-EoS.npz" file.

==============================================================================
'''

import time
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm
from pathlib import Path

from fast_water_EoS.io import read_thermo_data_file, read_EoS_file
from fast_water_EoS.misc import elapsed_time, timed, SI_prefix
from fast_water_EoS.free_energy_surface import FreeEnergySurface
from fast_water_EoS.delta_free_energy_surface import DeltaFreeEnergySurface
from fast_water_EoS.constants import (WATER_MASS_DENSITY_CONVERSION,
                                      AMBIENT_VOLUME, AMBIENT_TEMPERATURE)

_N_PLOT_POINTS = 200
_ISOCHORE_DENSITIES = [920.0, 960.0, 1000.0, 1040.0, 1080.0, 1120.0, 1160.0]
_ISOTHERM_TEMPS = [250.0, 275.0, 300.0, 325.0, 350.0, 375.0]
_ISOBAR_PRESSURES = [-1000.0, 0.0, 1000.0, 2000.0, 3000.0, 4000.0]
_DENSITY_RANGE = [880.0, 1180.0]
_TEMP_RANGE = [250.1, 374.9]
_PRESSURE_RANGE = [-1999.0, 9999.0]
_HEAT_CAPACITY_RANGE = [0.0, 0.00199]
_COMPRESSIBILITY_RANGE = [0.0, 0.00015]
_THERMAL_PRESSURE_RANGE = [-35.0, 35.0]
_THERMAL_EXPANSION_RANGE = [-0.00112, 0.00112]
_SAVEFIG_PARAMS = {'dpi': 300.0, 'bbox_inches': 'tight', 'pad_inches': 0.05}


def _color_spectrum(n: int):
    x = np.linspace(0.0, 1.0, n)
    return np.c_[x, 0.75 - (3.0 * ((x - 0.5)**2)), 1.0 - x], x


def _plot_surface(fes, grid, obs, idx, y_obs, y_obs_err, temp_range,
                  density_range, *, method, symbol, unit, scale, cmap, edge,
                  title, filename):

    V_plot, T_plot, rho_plot = grid
    V_obs, T_obs, rho_obs = obs
    f = getattr(fes, method)
    f_unc = getattr(fes, method + '_unc')
    y, y_err = y_obs[idx], y_obs_err[idx]

    mean_surface = f(V_plot, T_plot)
    unc_surface = f_unc(V_plot, T_plot)
    if scale in ('symmetric', 'asinh'):
        vmax = max(np.nanmax(np.abs(mean_surface)), np.max(np.abs(y)))
        if scale == 'asinh':
            norm = AsinhNorm(1.0, -vmax, vmax)
            levels = np.asarray(
                norm.inverse(np.linspace(0.0, 1.0, _N_PLOT_POINTS))
            )
            color_kw = {'norm': norm}
        else:
            levels = np.linspace(-vmax, vmax, _N_PLOT_POINTS)
            color_kw = {'vmin': -vmax, 'vmax': vmax}
    else:
        vmin = min(np.nanmin(mean_surface), np.min(y))
        if scale == 'nonneg':
            vmin = max(vmin, 0.0)
        vmax = max(np.nanmax(mean_surface), np.max(y))
        levels = np.linspace(vmin, vmax, _N_PLOT_POINTS)
        color_kw = {'vmin': vmin, 'vmax': vmax}
    errmax = max(np.nanmax(unc_surface), np.max(y_err))
    errlevels = np.linspace(0.0, errmax, _N_PLOT_POINTS)

    deviations = y - f(V_obs[idx], T_obs[idx])
    mae = SI_prefix(np.mean(np.abs(deviations)), unit)
    rmse = SI_prefix(np.sqrt(np.mean(deviations**2)), unit)

    tex_unit = '/'.join(rf'\text{{{u}}}' for u in unit.split('/'))
    panels = [
        (mean_surface, y, levels, cmap, color_kw, edge,
         rf'${symbol}(T,\rho)\;[{tex_unit}]$'),
        (unc_surface, y_err, errlevels, 'Reds', {'vmin': 0.0, 'vmax': errmax},
         'b', rf'$\sigma_{{{symbol}}}(T,\rho)\;[{tex_unit}]$'),
    ]
    fig, ax = plt.subplots(1, 2)
    fig.set_size_inches(12.0, 4.0)
    for a, (surface, points, lvls, cm, kw, ec, label) in zip(ax, panels):
        mask = np.isfinite(surface)
        art = a.tricontourf(T_plot[mask], rho_plot[mask], surface[mask],
                            levels=lvls, cmap=cm, **kw)
        a.scatter(T_obs[idx], rho_obs[idx], c=points, cmap=cm, ec=ec, **kw)
        fig.colorbar(art, ax=a, label=label)
        a.set_xlim(*temp_range)
        a.set_ylim(*density_range)
        a.set_xlabel(r'$T\;[\text{K}]$')
        a.set_ylabel(r'$\rho\;[\text{kg}/\text{m}^3]$')
    ax[0].set_title(f'Fitted (MAE = {mae}, RMSE = {rmse})')
    ax[1].set_title('Uncertainty')
    fig.suptitle(f'{title} against temperature and density')
    fig.tight_layout()
    fig.savefig(filename, **_SAVEFIG_PARAMS)
    plt.close(fig)


def _plot_curve_family(values, make_curves, panels, xlabel, xlim, title,
                       filename):
    colors, zorders = _color_spectrum(len(values))
    fig, ax = plt.subplots(2, 2, layout='constrained')
    fig.set_size_inches(9.0, 7.0)
    for value, color, zorder in zip(values, colors, zorders):
        curves = make_curves(value)
        if curves is None:
            continue
        label, x, ys = curves
        for k, (a, (y, y_err)) in enumerate(zip(ax.ravel(), ys)):
            a.fill_between(x, y - y_err, y + y_err, color=color, ec='none',
                           alpha=0.3, zorder=zorder)
            a.plot(x, y, '-', color=color, label=(label if k == 0 else None),
                   zorder=(1.0 + zorder))
    for a, (panel_title, ylabel, ylim) in zip(ax.ravel(), panels):
        a.set_xlim(*xlim)
        a.set_xlabel(xlabel)
        a.set_ylim(*ylim)
        a.set_ylabel(ylabel)
        a.set_title(panel_title)
    fig.suptitle(title)
    fig.legend(loc='outside right center')
    fig.savefig(filename, **_SAVEFIG_PARAMS)
    plt.close(fig)


def _curve(fes, method, V, T):
    return (getattr(fes, method)(V, T),
            2.0 * getattr(fes, method + '_unc')(V, T))


def _density_curve(fes, volumes, T, beta):
    p_unc = 2.0 * fes.pressure_unc(volumes, T)
    volumes_err = np.abs(volumes * beta * p_unc)
    return (WATER_MASS_DENSITY_CONVERSION / volumes,
            WATER_MASS_DENSITY_CONVERSION * volumes_err / (volumes**2))


def _trace_volumes(fes, p, T, start_idx, init_volume):
    p = np.broadcast_to(p, _N_PLOT_POINTS)
    T = np.broadcast_to(T, _N_PLOT_POINTS)
    volumes = np.full(_N_PLOT_POINTS, init_volume)
    for j in range(start_idx, _N_PLOT_POINTS):
        volumes[j:] = fes.volume_at_p(p[j], T[j], init_guess=volumes[j])
        if np.isnan(volumes[j]):
            break
    for j in range(start_idx, 0, -1):
        volumes[:j] = fes.volume_at_p(p[j-1], T[j-1], init_guess=volumes[j-1])
        if np.isnan(volumes[j-1]):
            break
    return volumes


def main() -> None:

    #-------------------------------------------------------------------------
    # Generate program description and parse input arguments

    prog_desc = ''
    for line in _PROG_DESC_HEADER.splitlines()[2:-1]:
        prog_desc += line + '\n'

    parser = argparse.ArgumentParser(
        prog='build_equation_of_state',
        description=prog_desc,
        usage='%(prog)s input_file [-o <output_dir>]',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        'input_file',
        help='input file to read data from',
    )
    parser.add_argument(
        '-o', '--output',
        default='EoS',
        dest='output_dir',
        help='output folder to save results and graphical outputs to',
    )
    parser.add_argument(
        '--baseline',
        default=None,
        dest='baseline_EoS',
        help='baseline EoS to fit model against',
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    #-------------------------------------------------------------------------
    # Read input file and fit free energy surface

    time_start_0 = time.time()

    data = read_thermo_data_file(args.input_file)
    (V_obs, T_obs, p_obs, p_obs_err, U_obs, U_obs_err, Cv_obs, Cv_obs_err,
     gamma_obs, gamma_obs_err) = data

    for failed, msg in [
        (np.any(np.isnan(V_obs)), 'NaN volume'),
        (np.any(V_obs < 0.0),     'negative volume'),
        (np.any(np.isnan(T_obs)), 'NaN temperature'),
        (np.any(T_obs < 0.0),     'negative temperature'),
    ]:
        if failed:
            raise RuntimeError(f'Cannot fit onto data point with {msg}!')
    for failed, msg in [
        (np.all(np.isnan(p_obs) | np.isnan(p_obs_err)), 'pressure'),
        (np.all(np.isnan(U_obs) | np.isnan(U_obs_err)), 'internal energy'),
    ]:
        if failed:
            raise RuntimeError(f'At least one {msg} data point is needed!')

    rho_obs = WATER_MASS_DENSITY_CONVERSION / V_obs
    valid_obs = (
        ((rho_obs >= _DENSITY_RANGE[0]) & (rho_obs <= _DENSITY_RANGE[1]))
        & (T_obs >= _TEMP_RANGE[0]) & (T_obs <= _TEMP_RANGE[1])
    )

    if args.baseline_EoS is None:
        fes = FreeEnergySurface()
        fes_file_name = 'EoS.npz'
    else:
        if args.baseline_EoS in ('iapws', 'gerg'):
            baseline_fes = FreeEnergySurface(args.baseline_EoS)
        else:
            baseline_fes = read_EoS_file(args.baseline_EoS)
        fes = DeltaFreeEnergySurface(baseline_fes)
        fes_file_name = 'delta-EoS.npz'

    fes.fit_to_data(*data)
    fes.save_to_file(output_dir / fes_file_name)

    print(f'Equation of state fitted in {elapsed_time(time_start_0)}.')

    #-------------------------------------------------------------------------
    # Plot observable surfaces

    rho_range = np.linspace(*_DENSITY_RANGE, _N_PLOT_POINTS)
    V_range = WATER_MASS_DENSITY_CONVERSION / rho_range
    T_range = np.linspace(*_TEMP_RANGE, _N_PLOT_POINTS)
    V_plot, T_plot = np.meshgrid(V_range, T_range)
    V_plot, T_plot = V_plot.ravel(), T_plot.ravel()
    rho_plot = WATER_MASS_DENSITY_CONVERSION / V_plot

    surfaces = [
        (U_obs, U_obs_err, 'Internal energy', dict(
            method='internal_energy', symbol='E', unit='eV', scale='linear',
            cmap='viridis', edge='white', filename='internal-energy.png',
        )),
        (p_obs, p_obs_err, 'Pressure', dict(
            method='pressure', symbol='p', unit='bar', scale='asinh',
            cmap='berlin', edge='lime', filename='pressure.png',
        )),
        (Cv_obs, Cv_obs_err, 'Heat capacity', dict(
            method='heat_capacity', symbol='C_V', unit='eV/K',
            scale='nonneg', cmap='viridis', edge='white',
            filename='heat-capacity.png',
        )),
        (gamma_obs, gamma_obs_err, 'Thermal pressure coefficient', dict(
            method='thermal_pressure_coefficient', symbol=r'\gamma',
            unit='bar/K', scale='symmetric', cmap='berlin', edge='white',
            filename='thermal-press-coeff.png',
        )),
    ]
    for y_obs, y_obs_err, name, kwargs in surfaces:
        idx = valid_obs & (np.isfinite(y_obs) & np.isfinite(y_obs_err))
        if np.count_nonzero(idx) <= 0:
            continue
        kwargs['filename'] = output_dir / kwargs['filename']
        kwargs['title'] = name
        with timed(f'{name} surface plotted'):
            _plot_surface(fes, (V_plot, T_plot, rho_plot),
                          (V_obs, T_obs, rho_obs), idx, y_obs, y_obs_err,
                          _TEMP_RANGE, _DENSITY_RANGE, **kwargs)

    #-------------------------------------------------------------------------
    # Plot isochores, isotherms, and isobars

    rho_label = r'$\rho\;[\text{kg}/\text{m}^3]$'
    p_label = r'$p\;[\text{bar}]$'
    T_label = r'$T\;[\text{K}]$'
    gamma_panel = ('Isochoric thermal pressure coefficient',
                   r'$\gamma\;[\text{bar}/\text{K}]$',
                   _THERMAL_PRESSURE_RANGE)
    alpha_panel = ('Isobaric thermal expansion coefficient',
                   r'$\alpha\;[\text{K}^{-1}]$', _THERMAL_EXPANSION_RANGE)
    beta_panel = ('Isothermal compressibility', r'$\beta\;[\text{bar}^{-1}]$',
                  _COMPRESSIBILITY_RANGE)
    density_panel = ('Density', rho_label, _DENSITY_RANGE)

    def isochore(density):
        label = r'$\rho\,=\,' + f'{density:.0f}' + r'\,\text{kg}/\text{m}^3$'
        vol = WATER_MASS_DENSITY_CONVERSION / density
        return label, T_range, [
            _curve(fes, 'pressure', vol, T_range),
            _curve(fes, 'heat_capacity', vol, T_range),
            _curve(fes, 'thermal_pressure_coefficient', vol, T_range),
            _curve(fes, 'compressibility', vol, T_range),
        ]

    def isotherm(temp):
        label = r'$T\,=\,' + f'{temp:.0f}' + r'\,\text{K}$'
        p_range = fes.pressure(V_range, temp)
        if np.all(np.isnan(p_range)):
            return None
        p_min = np.clip(np.nanmin(p_range) + 1.0, *_PRESSURE_RANGE)
        p_max = np.clip(np.nanmax(p_range) - 1.0, *_PRESSURE_RANGE)
        p_range = np.linspace(p_min, p_max, _N_PLOT_POINTS)
        volumes = _trace_volumes(fes, p_range, temp,
                                 np.argmin(np.abs(p_range)), AMBIENT_VOLUME)
        beta = _curve(fes, 'compressibility', volumes, temp)
        return label, p_range, [
            _density_curve(fes, volumes, temp, beta[0]),
            _curve(fes, 'thermal_pressure_coefficient', volumes, temp),
            _curve(fes, 'thermal_expansion_coefficient', volumes, temp),
            beta,
        ]

    def isobar(press):
        label = r'$p\,=\,' + f'{press:.0f}' + r'\,\text{bar}$'
        init_volume = fes.volume_at_p(press, AMBIENT_TEMPERATURE,
                                      init_guess=AMBIENT_VOLUME)
        if np.isnan(init_volume):
            return None
        volumes = _trace_volumes(
            fes, press, T_range,
            np.argmin(np.abs(T_range - AMBIENT_TEMPERATURE)), init_volume,
        )
        beta = _curve(fes, 'compressibility', volumes, T_range)
        return label, T_range, [
            _density_curve(fes, volumes, T_range, beta[0]),
            _curve(fes, 'isobaric_heat_capacity', volumes, T_range),
            _curve(fes, 'thermal_expansion_coefficient', volumes, T_range),
            beta,
        ]

    families = [
        ('Isochores', _ISOCHORE_DENSITIES, isochore, T_label, _TEMP_RANGE, [
            ('Pressure', p_label, _PRESSURE_RANGE),
            ('Isochoric heat capacity', r'$C_{V}\;[\text{eV}/\text{K}]$',
             _HEAT_CAPACITY_RANGE),
            gamma_panel,
            beta_panel,
        ]),
        ('Isotherms', _ISOTHERM_TEMPS, isotherm, p_label, _PRESSURE_RANGE, [
            density_panel,
            gamma_panel,
            alpha_panel,
            beta_panel,
        ]),
        ('Isobars', _ISOBAR_PRESSURES, isobar, T_label, _TEMP_RANGE, [
            density_panel,
            ('Isobaric heat capacity', r'$C_{p}\;[\text{eV}/\text{K}]$',
             _HEAT_CAPACITY_RANGE),
            alpha_panel,
            beta_panel,
        ]),
    ]
    for name, values, make_curves, xlabel, xlim, panels in families:
        with timed(f'{name} plotted'):
            _plot_curve_family(
                values, make_curves, panels, xlabel, xlim, name,
                output_dir / f'{name.lower()}.png',
            )

    print(f'Program complete in {elapsed_time(time_start_0)}.')

#=============================================================================
# Run from src

if __name__ == "__main__":
    main()
