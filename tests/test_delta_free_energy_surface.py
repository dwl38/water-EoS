import sys
import shutil
import fast_water_EoS.cli.build_equation_of_state
import fast_water_EoS.cli.suggest_new_state
import fast_water_EoS.cli.plot_EoS_with_data
from pathlib import Path


def test_delta_EoS_for_spce_against_spce(monkeypatch):
    output_dir = Path('test_logs/delta_EoS/spce_spce')
    if output_dir.is_dir():
        shutil.rmtree(output_dir)
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['build_equation_of_state', 'tests/thermo_data/data_spce.dat', '-o', 'test_logs/delta_EoS/spce_spce', '--baseline', 'test_logs/EoS/spce/EoS.npz'])
        fast_water_EoS.cli.build_equation_of_state.main()
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['suggest_new_state', 'tests/thermo_data/data_spce.dat', 'test_logs/delta_EoS/spce_spce/delta-EoS.npz', '-o', 'test_logs/delta_EoS/spce_spce'])
        fast_water_EoS.cli.suggest_new_state.main()
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['plot_EoS_with_data', 'tests/thermo_data/data_spce.dat', 'test_logs/delta_EoS/spce_spce/delta-EoS.npz', '-o', 'test_logs/delta_EoS/spce_spce'])
        fast_water_EoS.cli.plot_EoS_with_data.main()


def test_delta_EoS_for_spce_against_iapws(monkeypatch):
    output_dir = Path('test_logs/delta_EoS/spce_iapws')
    if output_dir.is_dir():
        shutil.rmtree(output_dir)
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['build_equation_of_state', 'tests/thermo_data/data_spce.dat', '-o', 'test_logs/delta_EoS/spce_iapws', '--baseline', 'iapws'])
        fast_water_EoS.cli.build_equation_of_state.main()
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['suggest_new_state', 'tests/thermo_data/data_spce.dat', 'test_logs/delta_EoS/spce_iapws/delta-EoS.npz', '-o', 'test_logs/delta_EoS/spce_iapws'])
        fast_water_EoS.cli.suggest_new_state.main()
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['plot_EoS_with_data', 'tests/thermo_data/data_spce.dat', 'test_logs/delta_EoS/spce_iapws/delta-EoS.npz', '-o', 'test_logs/delta_EoS/spce_iapws'])
        fast_water_EoS.cli.plot_EoS_with_data.main()


def test_delta_EoS_for_spce_against_gerg(monkeypatch):
    output_dir = Path('test_logs/delta_EoS/spce_gerg')
    if output_dir.is_dir():
        shutil.rmtree(output_dir)
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['build_equation_of_state', 'tests/thermo_data/data_spce.dat', '-o', 'test_logs/delta_EoS/spce_gerg', '--baseline', 'gerg'])
        fast_water_EoS.cli.build_equation_of_state.main()
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['suggest_new_state', 'tests/thermo_data/data_spce.dat', 'test_logs/delta_EoS/spce_gerg/delta-EoS.npz', '-o', 'test_logs/delta_EoS/spce_gerg'])
        fast_water_EoS.cli.suggest_new_state.main()
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['plot_EoS_with_data', 'tests/thermo_data/data_spce.dat', 'test_logs/delta_EoS/spce_gerg/delta-EoS.npz', '-o', 'test_logs/delta_EoS/spce_gerg'])
        fast_water_EoS.cli.plot_EoS_with_data.main()


def test_delta_EoS_for_spcfw_against_spce(monkeypatch):
    output_dir = Path('test_logs/delta_EoS/spcfw_spce')
    if output_dir.is_dir():
        shutil.rmtree(output_dir)
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['build_equation_of_state', 'tests/thermo_data/data_spcfw.dat', '-o', 'test_logs/delta_EoS/spcfw_spce', '--baseline', 'test_logs/EoS/spce/EoS.npz'])
        fast_water_EoS.cli.build_equation_of_state.main()
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['suggest_new_state', 'tests/thermo_data/data_spcfw.dat', 'test_logs/delta_EoS/spcfw_spce/delta-EoS.npz', '-o', 'test_logs/delta_EoS/spcfw_spce'])
        fast_water_EoS.cli.suggest_new_state.main()
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['plot_EoS_with_data', 'tests/thermo_data/data_spcfw.dat', 'test_logs/delta_EoS/spcfw_spce/delta-EoS.npz', '-o', 'test_logs/delta_EoS/spcfw_spce'])
        fast_water_EoS.cli.plot_EoS_with_data.main()


def test_delta_EoS_for_ccsdt_against_gerg(monkeypatch):
    output_dir = Path('test_logs/delta_EoS/ccsdt_gerg')
    if output_dir.is_dir():
        shutil.rmtree(output_dir)
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['build_equation_of_state', 'tests/thermo_data/data_ccsdt.dat', '-o', 'test_logs/delta_EoS/ccsdt_gerg', '--baseline', 'gerg'])
        fast_water_EoS.cli.build_equation_of_state.main()
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['suggest_new_state', 'tests/thermo_data/data_ccsdt.dat', 'test_logs/delta_EoS/ccsdt_gerg/delta-EoS.npz', '-o', 'test_logs/delta_EoS/ccsdt_gerg'])
        fast_water_EoS.cli.suggest_new_state.main()
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['plot_EoS_with_data', 'tests/thermo_data/data_ccsdt.dat', 'test_logs/delta_EoS/ccsdt_gerg/delta-EoS.npz', '-o', 'test_logs/delta_EoS/ccsdt_gerg'])
        fast_water_EoS.cli.plot_EoS_with_data.main()


