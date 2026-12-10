import pytest
import time
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from fast_water_EoS.reference.viscosity import IAPWSViscosity
from fast_water_EoS.observable_surface import ObservableSurface
from fast_water_EoS.constants import WATER_MASS_DENSITY_CONVERSION
from fast_water_EoS.misc import elapsed_time


@pytest.fixture
def logging_dir() -> Path:
    output_dir = Path('test_logs/observable-surface')
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def test_iapws_visc(logging_dir: Path):

    _N_PLOT_POINTS = 200
    _DENSITY_RANGE = [880.0, 1180.0]
    _TEMP_RANGE = [250.1, 374.9]
    _SAVEFIG_PARAMS = {'dpi': 300.0, 'bbox_inches': 'tight', 'pad_inches': 0.05}

    visc_ref = IAPWSViscosity()

    log_file = open(logging_dir / 'log.txt', 'w')
    time_start_0 = time.time()

    rho_range = np.linspace(*_DENSITY_RANGE, _N_PLOT_POINTS)
    V_range = WATER_MASS_DENSITY_CONVERSION / rho_range
    T_range = np.linspace(*_TEMP_RANGE, _N_PLOT_POINTS)
    V_plot, T_plot = np.meshgrid(V_range, T_range)
    V_plot, T_plot = V_plot.ravel(), T_plot.ravel()
    rho_plot = WATER_MASS_DENSITY_CONVERSION / V_plot

    mu_ref = visc_ref(V_plot, T_plot)
    mu_min, mu_max = np.min(mu_ref), np.max(mu_ref)
    levels = np.linspace(mu_min, mu_max, _N_PLOT_POINTS)

    fig, ax = plt.subplots(3, 2)
    fig.set_size_inches(12.0, 12.0)

    def render_plot(i, mu_plot, title, V_test=None, T_test=None, mu_test=None):
        row = (i + 1) // 2
        col = (i + 1) % 2
        idx = np.isfinite(mu_plot)
        art = ax[row][col].tricontourf(
            T_plot[idx], rho_plot[idx], mu_plot[idx],
            levels=levels, cmap='viridis', vmin=mu_min, vmax=mu_max,
        )
        cbar = fig.colorbar(art, ax=ax[row][col])
        cbar.set_label(r'$\mu(T,\rho)\;[\text{mPa}\cdot\text{s}]$')
        if mu_test is not None:
            ax[row][col].scatter(
                T_test, WATER_MASS_DENSITY_CONVERSION / V_test,
                c=mu_test, ec='w', cmap='viridis', vmin=mu_min, vmax=mu_max,
            )
        ax[row][col].set_xlim(*_TEMP_RANGE)
        ax[row][col].set_ylim(*_DENSITY_RANGE)
        ax[row][col].set_xlabel(r'$T\;[\text{K}]$')
        ax[row][col].set_ylabel(r'$\rho\;[\text{kg}/\text{m}^3]$')
        ax[row][col].set_title(title)

    render_plot(-1, mu_ref, 'Ref. function (IAPWS viscosity)')

    rng = np.random.default_rng()
    for i, N_FIT_POINTS in enumerate([50, 100, 200, 300, 400]):

        log_file.write(f'Testing fit on {N_FIT_POINTS} points...\n')
        time_start_1 = time.time()

        rho_test = rng.uniform(*_DENSITY_RANGE, N_FIT_POINTS)
        V_test = WATER_MASS_DENSITY_CONVERSION / rho_test
        T_test = rng.uniform(*_TEMP_RANGE, N_FIT_POINTS)
        mu_test = visc_ref(V_test, T_test)

        model = ObservableSurface()
        model.fit_to_data(V_test, T_test, mu_test, 0.07)
        log_file.write(f'    Fitted in {elapsed_time(time_start_1)}.\n')
        time_start_2 = time.time()

        mu_plot = model(V_plot, T_plot)
        render_plot(i, mu_plot, f'Fit on {N_FIT_POINTS} points', V_test, T_test, mu_test)
        log_file.write(f'    Plotted in {elapsed_time(time_start_2)}.\n')
        time_start_2 = time.time()

        sq_dev = np.sqrt(np.nanmean(((mu_plot / mu_ref) - 1.0)**2))
        log_file.write(f'    Rel. sq. dev. = {sq_dev}\n')

        model.save_to_file(logging_dir / 'read_write.npz')
        new_model = ObservableSurface()
        new_model.load_from_file(logging_dir / 'read_write.npz')
        mu_new = new_model(V_plot, T_plot)
        idx = np.isfinite(mu_new) & np.isfinite(mu_plot)
        assert np.allclose(mu_new[idx], mu_plot[idx])
        log_file.write(f'    Read/write test completed in {elapsed_time(time_start_2)}.\n')

        log_file.write(f'...tested in {elapsed_time(time_start_1)}.\n\n')

    fig.tight_layout()
    fig.savefig(logging_dir / 'viscosity-fit.png', **_SAVEFIG_PARAMS)

    log_file.write(f'All tests completed in {elapsed_time(time_start_0)}.\n')
    log_file.close()


