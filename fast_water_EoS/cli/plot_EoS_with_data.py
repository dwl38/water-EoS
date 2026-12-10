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
from matplotlib.colors import AsinhNorm
from pathlib import Path

from fast_water_EoS.io import read_file
from fast_water_EoS.misc import elapsed_time, SI_prefix
from fast_water_EoS.free_energy_surface import FreeEnergySurface
from fast_water_EoS.delta_free_energy_surface import DeltaFreeEnergySurface
from fast_water_EoS.constants import (
    WATER_MASS_DENSITY_CONVERSION,
    AMBIENT_VOLUME,
)
from fast_water_EoS.cli.build_equation_of_state import (
    _N_PLOT_POINTS,
    _SAVEFIG_PARAMS,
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

    if not Path(args.input_file).is_file():
        raise RuntimeError(f'File "{args.input_file}" not found.')
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    #-------------------------------------------------------------------------
    # Read input file and load free energy surface

    time_start_0 = time.time()

    data = read_file(args.input_file)
    V_obs = data[0]
    T_obs = data[1]
    p_obs = data[2]
    p_obs_err = data[3]
    U_obs = data[4]
    U_obs_err = data[5]
    Cv_obs = data[6]
    Cv_obs_err = data[7]
    gamma_obs = data[8]
    gamma_obs_err = data[9]

    if np.any(np.isnan(V_obs)):
        raise RuntimeError('Cannot plot data point with NaN volume!')
    if np.any(V_obs < 0.0):
        raise RuntimeError('Cannot plot negative volume!')
    if np.any(np.isnan(T_obs)):
        raise RuntimeError('Cannot plot data point with NaN temperature!')
    if np.any(T_obs < 0.0):
        raise RuntimeError('Cannot plot negative temperature!')
    
    rho_obs = WATER_MASS_DENSITY_CONVERSION / V_obs
    density_range = [np.min(rho_obs), np.max(rho_obs)]
    temp_range = [np.min(T_obs), np.max(T_obs)]

    if args.EoS_file == 'iapws':
        fes = FreeEnergySurface('iapws')
    elif args.EoS_file == 'gerg':
        fes = FreeEnergySurface('gerg')
    else:
        if not Path(args.EoS_file).is_file():
            raise RuntimeError(f'File "{args.EoS_file}" not found.')
        loaded = np.load(args.EoS_file)
        if ('V_ref' not in loaded) or ('T_ref' not in loaded):
            raise RuntimeError(f'File "{args.EoS_file}" is not a valid '
                               'FreeEnergySurface!')
        if 'method' in loaded:
            fes = FreeEnergySurface()
        else:
            fes = DeltaFreeEnergySurface()
        loaded.close()
        fes.load_from_file(args.EoS_file)

    #-------------------------------------------------------------------------
    # Plot internal energy surface

    time_start_1 = time.time()

    rho_range = np.linspace(*density_range, _N_PLOT_POINTS)
    V_range = WATER_MASS_DENSITY_CONVERSION / rho_range
    T_range = np.linspace(*temp_range, _N_PLOT_POINTS)
    V_plot, T_plot = np.meshgrid(V_range, T_range)
    V_plot, T_plot = V_plot.ravel(), T_plot.ravel()
    rho_plot = WATER_MASS_DENSITY_CONVERSION / V_plot

    idx = np.isfinite(U_obs) & np.isfinite(U_obs_err)

    if np.count_nonzero(idx) > 0:

        mean_surface = fes.internal_energy(V_plot, T_plot)
        unc_surface = fes.internal_energy_unc(V_plot, T_plot)
        vmin = min(np.nanmin(mean_surface), np.min(U_obs[idx]))
        vmax = max(np.nanmax(mean_surface), np.max(U_obs[idx]))
        levels = np.linspace(vmin, vmax, _N_PLOT_POINTS)
        errmax = max(np.nanmax(unc_surface), np.max(U_obs_err[idx]))
        errlevels = np.linspace(0.0, errmax, _N_PLOT_POINTS)

        obs_pred = fes.internal_energy(V_obs[idx], T_obs[idx])
        deviations = U_obs[idx] - obs_pred
        mae = SI_prefix(np.mean(np.abs(deviations)), 'eV')
        rmse = SI_prefix(np.sqrt(np.mean(deviations**2)), 'eV')

        fig, ax = plt.subplots(1, 2)
        fig.set_size_inches(12.0, 4.0)
        mask = np.isfinite(mean_surface)
        art = ax[0].tricontourf(T_plot[mask], rho_plot[mask],
                                mean_surface[mask], levels=levels,
                                cmap='viridis', vmin=vmin, vmax=vmax)
        ax[0].scatter(T_obs[idx], rho_obs[idx], c=U_obs[idx], cmap='viridis',
                      vmin=vmin, vmax=vmax, ec='white')
        fig.colorbar(art, ax=ax[0], label=r'$E(T,\rho)\;[\text{eV}]$')
        mask = np.isfinite(unc_surface)
        art = ax[1].tricontourf(T_plot[mask], rho_plot[mask],
                                unc_surface[mask], levels=errlevels,
                                cmap='Reds', vmin=0.0, vmax=errmax)
        ax[1].scatter(T_obs[idx], rho_obs[idx], c=U_obs_err[idx], cmap='Reds',
                      vmin=0.0, vmax=errmax, ec='b')
        fig.colorbar(art, ax=ax[1], label=r'$\sigma_{E}(T,\rho)\;[\text{eV}]$')
        for i in range(2):
            ax[i].set_xlim(*temp_range)
            ax[i].set_ylim(*density_range)
            ax[i].set_xlabel(r'$T\;[\text{K}]$')
            ax[i].set_ylabel(r'$\rho\;[\text{kg}/\text{m}^3]$')
        ax[0].set_title(f'Fitted (MAE = {mae}, RMSE = {rmse})')
        ax[1].set_title(f'Uncertainty')
        fig.suptitle('Total internal energy against temperature and density')
        fig.tight_layout()
        fig.savefig(output_dir / (_FILE_PREFIX + 'internal-energy.png'),
                    **_SAVEFIG_PARAMS)
        plt.close(fig)

        print('Internal energy surface plotted in '
              f'{elapsed_time(time_start_1)}.')

    #-------------------------------------------------------------------------
    # Plot pressure surface

    time_start_1 = time.time()

    idx = np.isfinite(p_obs) & np.isfinite(p_obs_err)

    if np.count_nonzero(idx) > 0:

        mean_surface = fes.pressure(V_plot, T_plot)
        unc_surface = fes.pressure_unc(V_plot, T_plot)
        vmax = max(np.nanmax(np.abs(mean_surface)),
                   np.max(np.abs(p_obs[idx])))
        norm = AsinhNorm(1.0, -vmax, vmax)
        levels = np.asarray(
            norm.inverse(np.linspace(0.0, 1.0, _N_PLOT_POINTS))
        )
        errmax = max(np.nanmax(unc_surface), np.max(p_obs_err[idx]))
        errlevels = np.linspace(0.0, errmax, _N_PLOT_POINTS)

        obs_pred = fes.pressure(V_obs[idx], T_obs[idx])
        deviations = p_obs[idx] - obs_pred
        mae = SI_prefix(np.mean(np.abs(deviations)), 'bar')
        rmse = SI_prefix(np.sqrt(np.mean(deviations**2)), 'bar')

        fig, ax = plt.subplots(1, 2)
        fig.set_size_inches(12.0, 4.0)
        mask = np.isfinite(mean_surface)
        art = ax[0].tricontourf(T_plot[mask], rho_plot[mask],
                                mean_surface[mask], levels=levels,
                                cmap='berlin', norm=norm)
        ax[0].scatter(T_obs[idx], rho_obs[idx], c=p_obs[idx], cmap='berlin',
                      norm=norm, ec='lime')
        fig.colorbar(art, ax=ax[0], label=r'$p(T,\rho)\;[\text{bar}]$')
        mask = np.isfinite(unc_surface)
        art = ax[1].tricontourf(T_plot[mask], rho_plot[mask],
                                unc_surface[mask], levels=errlevels,
                                cmap='Reds', vmin=0.0, vmax=errmax)
        ax[1].scatter(T_obs[idx], rho_obs[idx], c=p_obs_err[idx], cmap='Reds',
                      vmin=0.0, vmax=errmax, ec='b')
        fig.colorbar(art, ax=ax[1],
                     label=(r'$\sigma_{p}(T,\rho)\;[\text{bar}]$'))
        for i in range(2):
            ax[i].set_xlim(*temp_range)
            ax[i].set_ylim(*density_range)
            ax[i].set_xlabel(r'$T\;[\text{K}]$')
            ax[i].set_ylabel(r'$\rho\;[\text{kg}/\text{m}^3]$')
        ax[0].set_title(f'Fitted (MAE = {mae}, RMSE = {rmse})')
        ax[1].set_title(f'Uncertainty')
        fig.suptitle('Pressure against temperature and density')
        fig.tight_layout()
        fig.savefig(output_dir / (_FILE_PREFIX + 'pressure.png'),
                    **_SAVEFIG_PARAMS)
        plt.close(fig)

        print(f'Pressure surface plotted in {elapsed_time(time_start_1)}.')

    #-------------------------------------------------------------------------
    # Plot heat capacity surface

    time_start_1 = time.time()

    idx = np.isfinite(Cv_obs) & np.isfinite(Cv_obs_err)

    if np.count_nonzero(idx) > 0:

        mean_surface = fes.heat_capacity(V_plot, T_plot)
        unc_surface = fes.heat_capacity_unc(V_plot, T_plot)
        vmin = max(min(np.nanmin(mean_surface), np.min(Cv_obs[idx])), 0.0)
        vmax = max(np.nanmax(mean_surface), np.max(Cv_obs[idx]))
        levels = np.linspace(vmin, vmax, _N_PLOT_POINTS)
        errmax = max(np.nanmax(unc_surface), np.max(Cv_obs_err[idx]))
        errlevels = np.linspace(0.0, errmax, _N_PLOT_POINTS)

        obs_pred = fes.heat_capacity(V_obs[idx], T_obs[idx])
        deviations = Cv_obs[idx] - obs_pred
        mae = SI_prefix(np.mean(np.abs(deviations)), 'eV/K')
        rmse = SI_prefix(np.sqrt(np.mean(deviations**2)), 'eV/K')

        fig, ax = plt.subplots(1, 2)
        fig.set_size_inches(12.0, 4.0)
        mask = np.isfinite(mean_surface)
        art = ax[0].tricontourf(T_plot[mask], rho_plot[mask],
                                mean_surface[mask], levels=levels,
                                cmap='viridis', vmin=vmin, vmax=vmax)
        ax[0].scatter(T_obs[idx], rho_obs[idx], c=Cv_obs[idx], cmap='viridis',
                      vmin=vmin, vmax=vmax, ec='white')
        fig.colorbar(art, ax=ax[0],
                     label=r'$C_V(T,\rho)\;[\text{eV}/\text{K}]$')
        mask = np.isfinite(unc_surface)
        art = ax[1].tricontourf(T_plot[mask], rho_plot[mask],
                                unc_surface[mask], levels=errlevels,
                                cmap='Reds', vmin=0.0, vmax=errmax)
        ax[1].scatter(T_obs[idx], rho_obs[idx], c=Cv_obs_err[idx],
                      cmap='Reds', vmin=0.0, vmax=errmax, ec='b')
        fig.colorbar(art, ax=ax[1],
                     label=r'$\sigma_{C_V}(T,\rho)\;[\text{eV}/\text{K}]$')
        for i in range(2):
            ax[i].set_xlim(*temp_range)
            ax[i].set_ylim(*density_range)
            ax[i].set_xlabel(r'$T\;[\text{K}]$')
            ax[i].set_ylabel(r'$\rho\;[\text{kg}/\text{m}^3]$')
        ax[0].set_title(f'Fitted (MAE = {mae}, RMSE = {rmse})')
        ax[1].set_title(f'Uncertainty')
        fig.suptitle('Heat capacity against temperature and density')
        fig.tight_layout()
        fig.savefig(output_dir / (_FILE_PREFIX + 'heat-capacity.png'),
                    **_SAVEFIG_PARAMS)
        plt.close(fig)

        print('Heat capacity surface plotted in '
              f'{elapsed_time(time_start_1)}.')

    #-------------------------------------------------------------------------
    # Plot thermal pressure coefficient surface

    time_start_1 = time.time()

    idx = np.isfinite(gamma_obs) & np.isfinite(gamma_obs_err)

    if np.count_nonzero(idx) > 0:

        mean_surface = fes.thermal_pressure_coefficient(V_plot, T_plot)
        unc_surface = fes.thermal_pressure_coefficient_unc(V_plot, T_plot)
        vmax = max(np.nanmax(np.abs(mean_surface)),
                   np.max(np.abs(gamma_obs[idx])))
        levels = np.linspace(-vmax, vmax, _N_PLOT_POINTS)
        errmax = max(np.nanmax(unc_surface), np.max(gamma_obs_err[idx]))
        errlevels = np.linspace(0.0, errmax, _N_PLOT_POINTS)

        obs_pred = fes.thermal_pressure_coefficient(V_obs[idx], T_obs[idx])
        deviations = gamma_obs[idx] - obs_pred
        mae = SI_prefix(np.mean(np.abs(deviations)), 'bar/K')
        rmse = SI_prefix(np.sqrt(np.mean(deviations**2)), 'bar/K')

        fig, ax = plt.subplots(1, 2)
        fig.set_size_inches(12.0, 4.0)
        mask = np.isfinite(mean_surface)
        art = ax[0].tricontourf(T_plot[mask], rho_plot[mask],
                                mean_surface[mask], levels=levels,
                                cmap='berlin', vmin=(-vmax), vmax=vmax)
        ax[0].scatter(T_obs[idx], rho_obs[idx], c=gamma_obs[idx],
                      cmap='berlin', vmin=(-vmax), vmax=vmax, ec='white')
        fig.colorbar(art, ax=ax[0],
                     label=r'$\gamma(T,\rho)\;[\text{bar}/\text{K}]$')
        mask = np.isfinite(unc_surface)
        art = ax[1].tricontourf(T_plot[mask], rho_plot[mask],
                                unc_surface[mask], levels=errlevels,
                                cmap='Reds', vmin=0.0, vmax=errmax)
        ax[1].scatter(T_obs[idx], rho_obs[idx], c=gamma_obs_err[idx],
                      cmap='Reds', vmin=0.0, vmax=errmax, ec='b')
        fig.colorbar(art, ax=ax[1],
                     label=(r'$\sigma_{\gamma}(T,\rho)\;[\text{bar}/'
                            r'\text{K}]$'))
        for i in range(2):
            ax[i].set_xlim(*temp_range)
            ax[i].set_ylim(*density_range)
            ax[i].set_xlabel(r'$T\;[\text{K}]$')
            ax[i].set_ylabel(r'$\rho\;[\text{kg}/\text{m}^3]$')
        ax[0].set_title(f'Fitted (MAE = {mae}, RMSE = {rmse})')
        ax[1].set_title(f'Uncertainty')
        fig.suptitle('Thermal pressure coefficient against temperature and '
                     'density')
        fig.tight_layout()
        fig.savefig(output_dir / (_FILE_PREFIX + 'thermal-press-coeff.png'),
                    **_SAVEFIG_PARAMS)
        plt.close(fig)

        print('Thermal pressure coefficient surface plotted in '
              f'{elapsed_time(time_start_1)}.')

    #-------------------------------------------------------------------------
    # Plot isochores

    time_start_1 = time.time()

    unique_densities = np.sort(np.unique(rho_obs))
    isochore_densities = list()
    for candidate_density in unique_densities:
        if np.sum(rho_obs == candidate_density) > 3:
            isochore_densities.append(candidate_density)

    if len(isochore_densities) > 1:

        x = np.linspace(0.0, 1.0, len(isochore_densities))
        colors = np.c_[x, 0.75 - (3.0 * ((x - 0.5)**2)), 1.0 - x]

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
                           p_obs, p_obs_err, mask, ax[0][1], color, zorder)
            _plot_isocurve(vol, T_range, T_range, fes.heat_capacity,
                           fes.heat_capacity_unc, T_obs, np.zeros_like(T_obs),
                           Cv_obs, Cv_obs_err, mask, ax[1][0], color, zorder)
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

        print(f'Isochores plotted in {elapsed_time(time_start_1)}.')

    #-------------------------------------------------------------------------
    # Plot isotherms

    time_start_1 = time.time()

    unique_temps = np.sort(np.unique(T_obs))
    isotherm_temps = list()
    for candidate_temp in unique_temps:
        if np.sum(T_obs == candidate_temp) > 3:
            isotherm_temps.append(candidate_temp)

    if len(isotherm_temps) > 1:

        x = np.linspace(0.0, 1.0, len(isotherm_temps))
        colors = np.c_[x, 0.75 - (3.0 * ((x - 0.5)**2)), 1.0 - x]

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
            start_idx = np.argmin(np.abs(p_range))
            volumes = np.full(_N_PLOT_POINTS, AMBIENT_VOLUME)
            for j in range(start_idx, _N_PLOT_POINTS):
                volumes[j:] = fes.volume_at_p(
                    p_range[j],
                    temp,
                    init_guess=volumes[j],
                )
                if np.isnan(volumes[j]):
                    break
            for j in range(start_idx, 0, -1):
                volumes[:j] = fes.volume_at_p(
                    p_range[j-1],
                    temp,
                    init_guess=volumes[j-1],
                )
                if np.isnan(volumes[j-1]):
                    break
            densities = WATER_MASS_DENSITY_CONVERSION / volumes
            beta = fes.compressibility(volumes, temp)
            p_unc = 2.0 * fes.pressure_unc(volumes, temp)
            volumes_err = np.abs(volumes * beta * p_unc)
            densities_err = (WATER_MASS_DENSITY_CONVERSION * volumes_err
                             / (volumes**2))
            mask = (T_obs == temp)
            _plot_isocurve(volumes, temp, p_range, fes.internal_energy,
                           fes.internal_energy_unc, p_obs, p_obs_err, U_obs,
                           U_obs_err, mask, ax[0][0], color, zorder,
                           label=label)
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
                           fes.heat_capacity_unc, p_obs, p_obs_err, Cv_obs,
                           Cv_obs_err, mask, ax[1][0], color, zorder)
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

        print(f'Isotherms plotted in {elapsed_time(time_start_1)}.')

    print(f'Program complete in {elapsed_time(time_start_0)}.')

#=============================================================================
# Run from src

if __name__ == "__main__":
    main()