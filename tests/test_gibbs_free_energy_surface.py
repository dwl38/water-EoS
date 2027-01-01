import numpy as np
import pytest

from fast_water_EoS.free_energy_surface import FreeEnergySurface
from fast_water_EoS.delta_free_energy_surface import DeltaFreeEnergySurface
from fast_water_EoS.gibbs_free_energy_surface import GibbsFreeEnergySurface


def _fit(fes):
    """Fit `fes` to liquid water data generated from IAPWS-95."""
    ref = FreeEnergySurface('iapws')
    V, T = np.meshgrid(np.linspace(29.0, 31.0, 8),
                       np.linspace(280.0, 360.0, 8))
    V, T = V.ravel(), T.ravel()
    p, U = ref.pressure(V, T), ref.internal_energy(V, T)
    fes.fit_to_data(V, T, p, np.full_like(p, 10.0), U, np.full_like(U, 1e-4))
    return fes


@pytest.fixture(scope='module')
def fes():
    return _fit(FreeEnergySurface(N_models=20))


def _sample(fes, p_min, p_max, N=2000):
    """Points (V, T, p) of `fes` with pressures inside `[p_min, p_max]`."""
    rng = np.random.default_rng(0)
    V = rng.uniform(29.0, 31.0, N)
    T = rng.uniform(280.0, 360.0, N)
    p = fes.pressure(V, T)
    idx = (p > p_min) & (p < p_max)
    assert np.count_nonzero(idx) > 50
    return V[idx], T[idx], p[idx]


def _check_accuracy(gfes, fes, p_min, p_max):
    V, T, p = _sample(fes, p_min, p_max)
    assert np.allclose(gfes.volume(p, T), V, rtol=1e-4, atol=0.0)
    assert np.allclose(gfes.gibbs_free_energy(p, T),
                       fes.gibbs_free_energy(V, T), rtol=0.0, atol=1e-5)


def test_matches_source(fes):
    gfes = GibbsFreeEnergySurface(fes, N_models=20)
    _check_accuracy(gfes, fes, 1.0, 1e+5)
    _, T, p = _sample(fes, 1.0, 1e+5)
    for name in ('volume_unc', 'gibbs_free_energy_unc'):
        unc = getattr(gfes, name)(p, T)
        assert np.all(np.isfinite(unc) & (unc >= 0.0))


@pytest.mark.parametrize('p_min, p_max', [(500.0, 2000.0), (-500.0, 1000.0)])
def test_pressure_limits(fes, p_min, p_max):
    gfes = GibbsFreeEnergySurface(fes, p_min=p_min, p_max=p_max, N_models=0)
    _check_accuracy(gfes, fes, p_min + 1.0, p_max - 1.0)
    T = 320.0
    assert np.all(np.isnan(gfes.volume([p_min - 50.0, p_max + 50.0], T)))


def test_delta_source(fes):
    delta = _fit(DeltaFreeEnergySurface(fes, N_models=20))
    gfes = GibbsFreeEnergySurface(delta, N_models=0)
    _check_accuracy(gfes, delta, 1.0, 1e+5)


def test_save_and_load(fes, tmp_path):
    gfes = GibbsFreeEnergySurface(fes, N_models=20)
    gfes.save_to_file(tmp_path / 'gfes.npz')
    loaded = GibbsFreeEnergySurface()
    loaded.load_from_file(tmp_path / 'gfes.npz')
    _, T, p = _sample(fes, 1.0, 1e+5)
    for name in ('volume', 'gibbs_free_energy', 'volume_unc'):
        assert np.allclose(getattr(loaded, name)(p, T),
                           getattr(gfes, name)(p, T))


def test_fixed_preset_rejected():
    with pytest.raises(RuntimeError):
        GibbsFreeEnergySurface(FreeEnergySurface('iapws'))
