#! /usr/bin/env python

_PROG_DESC_HEADER = '''
==============================================================================
 This program takes in the same input data as `build_equation_of_state`, as
 well as the Equation of State fitting by said program, and regenerates the
 plots but with axes rescaled to the data. Use as:

 >    python plot_EoS_with_data.py <input_file> <EoS_file> [-o <output_dir>]

 where `input_file` is the same as with `build_equation_of_state`, while
 `EoS_file` is the .npz file produced by `build_equation_of_state`.

==============================================================================
'''

import time
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from fast_water_EoS.io import read_thermo_data_file, read_EoS_file
from fast_water_EoS.misc import elapsed_time, timed
from fast_water_EoS.free_energy_surface import FreeEnergySurface
from fast_water_EoS.constants import (WATER_MASS_DENSITY_CONVERSION,
                                      AMBIENT_VOLUME)
from fast_water_EoS.cli.build_equation_of_state import (
    _color_spectrum, _plot_surface, _density_curve, _trace_volumes,
    _N_PLOT_POINTS, _SAVEFIG_PARAMS,
)

_FILE_PREFIX = 'plot-w-data-'


def _plot_isocurve(
        V_pts, T_pts, x_pts, curve_f, curve_f_unc, x_obs, x_obs_err, y_obs,
        y_obs_err, mask, ax, color, zorder, label=None,
    ) -> None:
    curve_nom = curve_f(V_pts, T_pts)
    curve_err = 2.0 * curve_f_unc(V_pts, T_pts)
    ax.fill_between(x_pts, curve_nom - curve_err, curve_nom + curve_err,
                    color=color, ec='none', alpha=0.3, zorder=zorder)
    ax.plot(x_pts, curve_nom, '-', color=color, label=label,
            zorder=(1.0 + zorder))
    idx = mask & (np.isfinite(y_obs) & np.isfinite(y_obs_err))
    if np.count_nonzero(idx) > 0:
        ax.errorbar(x_obs[idx], y_obs[idx], xerr=(2.0 * x_obs_err[idx]),
                    yerr=(2.0 * y_obs_err[idx]), fmt='o', color=color,
                    mec=color, mfc='none', zorder=(1.1 + zorder))


def main() -> None:

    #-------------------------------------------------------------------------
    # Generate program description and parse input arguments

    prog_desc = ''
    for line in _PROG_DESC_HEADER.splitlines()[2:-1]:
        prog_desc += line + '\n'

    parser = argparse.ArgumentParser(
        prog='plot_EoS_with_data',
        description=prog_desc,
        usage='%(prog)s input_file EoS_file [-o <output_dir>]',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        'input_file',
        help='input file to read data from',
    )
    parser.add_argument(
        'EoS_file',
        help='file containing EoS model parameters',
    )
    parser.add_argument(
        '-o', '--output',
        default='EoS',
        dest='output_dir',
        help='output folder to save results and graphical outputs to',
    )
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    #-------------------------------------------------------------------------
    # Read input file and load free energy surface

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
    
    rho_obs = WATER_MASS_DENSITY_CONVERSION / V_obs
    density_range = [np.min(rho_obs), np.max(rho_obs)]
    temp_range = [np.min(T_obs), np.max(T_obs)]

    if args.EoS_file == 'iapws':
        fes = FreeEnergySurface('iapws')
    elif args.EoS_file == 'gerg':
        fes = FreeEnergySurface('gerg')
    else:
        fes = read_EoS_file(args.EoS_file)

    #-------------------------------------------------------------------------
    # Plot observable surfaces

    rho_range = np.linspace(*density_range, _N_PLOT_POINTS)
    V_range = WATER_MASS_DENSITY_CONVERSION / rho_range
    T_range = np.linspace(*temp_range, _N_PLOT_POINTS)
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
        idx = np.isfinite(y_obs) & np.isfinite(y_obs_err)
        if np.count_nonzero(idx) <= 0:
            continue
        kwargs['filename'] = output_dir / kwargs['filename']
        kwargs['title'] = name
        with timed(f'{name} surface plotted'):
            _plot_surface(fes, (V_plot, T_plot, rho_plot),
                          (V_obs, T_obs, rho_obs), idx, y_obs, y_obs_err,
                          temp_range, density_range, **kwargs)

    #-------------------------------------------------------------------------
    # Plot isochores

    unique_densities = np.sort(np.unique(rho_obs))
    isochore_densities = list()
    for candidate_density in unique_densities:
        if np.sum(rho_obs == candidate_density) > 3:
            isochore_densities.append(candidate_density)

    if len(isochore_densities) > 1:
        with timed('Isochores plotted'):
            colors, x = _color_spectrum(len(isochore_densities))
            fig, ax = plt.subplots(2, 2, layout='constrained')
            fig.set_size_inches(9.0, 7.0)
            for density, color, zorder in zip(isochore_densities, colors, x):
                label = (r'$\rho\,=\,' + f'{density:.0f}'
                        + r'\,\text{kg}/\text{m}^3$')
                vol = WATER_MASS_DENSITY_CONVERSION / density
                mask = (rho_obs == density)
                _plot_isocurve(vol, T_range, T_range, fes.internal_energy,
                               fes.internal_energy_unc, T_obs,
                               np.zeros_like(T_obs), U_obs, U_obs_err, mask,
                               ax[0][0], color, zorder, label=label)
                _plot_isocurve(vol, T_range, T_range, fes.pressure,
                               fes.pressure_unc, T_obs, np.zeros_like(T_obs),
                               p_obs, p_obs_err, mask, ax[0][1], color,
                               zorder)
                _plot_isocurve(vol, T_range, T_range, fes.heat_capacity,
                               fes.heat_capacity_unc, T_obs,
                               np.zeros_like(T_obs), Cv_obs, Cv_obs_err, mask,
                               ax[1][0], color, zorder)
                _plot_isocurve(vol, T_range, T_range,
                               fes.thermal_pressure_coefficient,
                               fes.thermal_pressure_coefficient_unc, T_obs,
                               np.zeros_like(T_obs), gamma_obs, gamma_obs_err,
                               mask, ax[1][1], color, zorder)
            for i in range(2):
                for j in range(2):
                    ax[i][j].set_xlabel(r'$T\;[\text{K}]$')
            ax[0][0].set_ylabel(r'$U\;[\text{eV}]$')
            ax[0][0].set_title('Internal energy')
            ax[0][1].set_ylabel(r'$p\;[\text{bar}]$')
            ax[0][1].set_title('Pressure')
            ax[1][0].set_ylabel(r'$C_{V}\;[\text{eV}/\text{K}]$')
            ax[1][0].set_title('Isochoric heat capacity')
            ax[1][1].set_ylabel(r'$\gamma\;[\text{bar}/\text{K}]$')
            ax[1][1].set_title('Isochoric thermal pressure coefficient')
            fig.suptitle('Isochores')
            fig.legend(loc='outside right center')
            fig.savefig(output_dir / (_FILE_PREFIX + 'isochores.png'),
                        **_SAVEFIG_PARAMS)
            plt.close(fig)

    #-------------------------------------------------------------------------
    # Plot isotherms

    unique_temps = np.sort(np.unique(T_obs))
    isotherm_temps = list()
    for candidate_temp in unique_temps:
        if np.sum(T_obs == candidate_temp) > 3:
            isotherm_temps.append(candidate_temp)

    if len(isotherm_temps) > 1:
        with timed('Isotherms plotted'):
            colors, x = _color_spectrum(len(isotherm_temps))
            fig, ax = plt.subplots(2, 2, layout='constrained')
            fig.set_size_inches(9.0, 7.0)
            for temp, color, zorder in zip(isotherm_temps, colors, x):
                label = r'$T\,=\,' + f'{temp:.0f}' + r'\,\text{K}$'
                p_range = fes.pressure(V_range, temp)
                if np.all(np.isnan(p_range)):
                    continue
                p_min = np.nanmin(p_range) + 1.0
                p_max = np.nanmax(p_range) - 1.0
                p_range = np.linspace(p_min, p_max, _N_PLOT_POINTS)
                volumes = _trace_volumes(fes, p_range, temp,
                                         np.argmin(np.abs(p_range)),
                                         AMBIENT_VOLUME)
                densities, densities_err = _density_curve(
                    fes, volumes, temp, fes.compressibility(volumes, temp),
                )
                mask = (T_obs == temp)
                _plot_isocurve(volumes, temp, p_range, fes.internal_energy,
                               fes.internal_energy_unc, p_obs, p_obs_err,
                               U_obs, U_obs_err, mask, ax[0][0], color,
                               zorder, label=label)
                ax[0][1].fill_between(p_range, densities - densities_err,
                                      densities + densities_err, color=color,
                                      ec='none', alpha=0.3, zorder=zorder)
                ax[0][1].plot(p_range, densities, '-', color=color,
                              zorder=(1.0 + zorder))
                idx = mask & (np.isfinite(p_obs) & np.isfinite(p_obs_err))
                if np.count_nonzero(mask) > 0:
                    ax[0][1].errorbar(p_obs[idx], rho_obs[idx],
                                      xerr=(2.0 * p_obs_err[idx]), fmt='o',
                                      color=color, mec=color, mfc='none',
                                      zorder=(1.1 + zorder))
                _plot_isocurve(volumes, temp, p_range, fes.heat_capacity,
                               fes.heat_capacity_unc, p_obs, p_obs_err,
                               Cv_obs, Cv_obs_err, mask, ax[1][0], color,
                               zorder)
                _plot_isocurve(volumes, temp, p_range,
                               fes.thermal_pressure_coefficient,
                               fes.thermal_pressure_coefficient_unc, p_obs,
                               p_obs_err, gamma_obs, gamma_obs_err, mask,
                               ax[1][1], color, zorder)
            for i in range(2):
                for j in range(2):
                    ax[i][j].set_xlabel(r'$p\;[\text{bar}]$')
            ax[0][0].set_ylabel(r'$U\;[\text{eV}]$')
            ax[0][0].set_title('Internal energy')
            ax[0][1].set_ylabel(r'$\rho\;[\text{kg}/\text{m}^3]$')
            ax[0][1].set_title('Density')
            ax[1][0].set_ylabel(r'$C_{V}\;[\text{eV}/\text{K}]$')
            ax[1][0].set_title('Isochoric heat capacity')
            ax[1][1].set_ylabel(r'$\gamma\;[\text{bar}/\text{K}]$')
            ax[1][1].set_title('Isochoric thermal pressure coefficient')
            fig.suptitle('Isotherms')
            fig.legend(loc='outside right center')
            fig.savefig(output_dir / (_FILE_PREFIX + 'isotherms.png'),
                        **_SAVEFIG_PARAMS)
            plt.close(fig)

    print(f'Program complete in {elapsed_time(time_start_0)}.')

#=============================================================================
# Run from src

if __name__ == "__main__":
    main()