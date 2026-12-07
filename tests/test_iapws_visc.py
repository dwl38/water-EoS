import pytest
import time
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from fast_water_EoS.reference.viscosity import IAPWSViscosity
from fast_water_EoS.constants import WATER_MASS_DENSITY_CONVERSION
from fast_water_EoS.misc import elapsed_time


@pytest.fixture
def logging_dir() -> Path:
    output_dir = Path('test_logs/visc-IAPWS')
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def test_iapws_visc(logging_dir: Path):

    _N_PLOT_POINTS = 200
    _DENSITY_RANGE = [880.0, 1180.0]
    _TEMP_RANGE = [250.1, 374.9]
    _SAVEFIG_PARAMS = {'dpi': 300.0, 'bbox_inches': 'tight', 'pad_inches': 0.05}

    visc = IAPWSViscosity()

    log_file = open(logging_dir / 'log.txt', 'w')
    time_start_0 = time.time()

    TEST_POINTS = [
        [ 298.15,  998, 0.889735100],
        [ 298.15, 1200, 1.437649467],
        [ 373.15, 1000, 0.307883622],
        [ 433.15,    1, 0.014538324],
        [ 433.15, 1000, 0.217685358],
        [ 873.15,    1, 0.032619287],
        [ 873.15,  100, 0.035802262],
        [ 873.15,  600, 0.077430195],
        [1173.15,    1, 0.044217245],
        [1173.15,  100, 0.047640433],
        [1173.15,  400, 0.064154608],
    ]
    TEST_POINTS = np.asarray(TEST_POINTS, dtype=float)
    test_V = WATER_MASS_DENSITY_CONVERSION / TEST_POINTS[:,1]
    test_T = TEST_POINTS[:,0]
    test_mu = visc(test_V, test_T)
    assert np.allclose(test_mu, TEST_POINTS[:,2], atol=0.00015)
    
    log_file.write(f'Fixed values test completed in {elapsed_time(time_start_0)}.\n')
    time_start_1 = time.time()

    rho_range = np.linspace(*_DENSITY_RANGE, _N_PLOT_POINTS)
    V_range = WATER_MASS_DENSITY_CONVERSION / rho_range
    T_range = np.linspace(*_TEMP_RANGE, _N_PLOT_POINTS)
    V_plot, T_plot = np.meshgrid(V_range, T_range)
    V_plot, T_plot = V_plot.ravel(), T_plot.ravel()
    rho_plot = WATER_MASS_DENSITY_CONVERSION / V_plot

    mu_plot = visc(V_plot, T_plot)
    mu_min, mu_max = np.min(mu_plot), np.max(mu_plot)
    levels = np.linspace(mu_min, mu_max, _N_PLOT_POINTS)

    fig, ax = plt.subplots()
    fig.set_size_inches(6.0, 4.0)
    art = ax.tricontourf(T_plot, rho_plot, mu_plot, levels=levels, cmap='viridis', vmin=mu_min, vmax=mu_max)
    cbar = fig.colorbar(art, ax=ax)
    cbar.set_label(r'$\mu(T,\rho)\;[\text{mPa}\cdot\text{s}]$')
    ax.set_xlim(*_TEMP_RANGE)
    ax.set_ylim(*_DENSITY_RANGE)
    ax.set_xlabel(r'$T\;[\text{K}]$')
    ax.set_ylabel(r'$\rho\;[\text{kg}/\text{m}^3]$')
    ax.set_title('Viscosity against temperature and density')
    fig.savefig(logging_dir / 'viscosity.png', **_SAVEFIG_PARAMS)

    log_file.write(f'Plotted viscosities in {elapsed_time(time_start_1)}.\n')
    log_file.write(f'All tests completed in {elapsed_time(time_start_0)}.\n')
    log_file.close()


