import sys
import shutil
import fast_water_EoS.cli.build_equation_of_state
import fast_water_EoS.cli.suggest_new_state
import fast_water_EoS.cli.plot_EoS_with_data
from pathlib import Path


def test_build_EoS(monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['build_equation_of_state', 'tests/thermo_data/data_gerg.txt', '-o', 'test_logs/EoS/gerg'])
        fast_water_EoS.cli.build_equation_of_state.main()


def test_build_EoS_w_Cv(monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['build_equation_of_state', 'tests/thermo_data/data_gerg_w_Cv.txt', '-o', 'test_logs/EoS/gerg_w_Cv'])
        fast_water_EoS.cli.build_equation_of_state.main()


def test_build_EoS_w_gamma(monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['build_equation_of_state', 'tests/thermo_data/data_gerg_w_gamma.txt', '-o', 'test_logs/EoS/gerg_w_gamma'])
        fast_water_EoS.cli.build_equation_of_state.main()


def test_EoS_for_spce(monkeypatch):
    output_dir = Path('test_logs/EoS/spce')
    if output_dir.is_dir():
        shutil.rmtree(output_dir)
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['build_equation_of_state', 'tests/thermo_data/data_spce.dat', '-o', 'test_logs/EoS/spce'])
        fast_water_EoS.cli.build_equation_of_state.main()
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['suggest_new_state', 'tests/thermo_data/data_spce.dat', 'test_logs/EoS/spce/EoS.npz', '-o', 'test_logs/EoS/spce'])
        fast_water_EoS.cli.suggest_new_state.main()
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['plot_EoS_with_data', 'tests/thermo_data/data_spce.dat', 'test_logs/EoS/spce/EoS.npz', '-o', 'test_logs/EoS/spce'])
        fast_water_EoS.cli.plot_EoS_with_data.main()


def test_EoS_for_spcfw(monkeypatch):
    output_dir = Path('test_logs/EoS/spcfw')
    if output_dir.is_dir():
        shutil.rmtree(output_dir)
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['build_equation_of_state', 'tests/thermo_data/data_spcfw.dat', '-o', 'test_logs/EoS/spcfw'])
        fast_water_EoS.cli.build_equation_of_state.main()
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['suggest_new_state', 'tests/thermo_data/data_spcfw.dat', 'test_logs/EoS/spcfw/EoS.npz', '-o', 'test_logs/EoS/spcfw'])
        fast_water_EoS.cli.suggest_new_state.main()
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['plot_EoS_with_data', 'tests/thermo_data/data_spcfw.dat', 'test_logs/EoS/spcfw/EoS.npz', '-o', 'test_logs/EoS/spcfw'])
        fast_water_EoS.cli.plot_EoS_with_data.main()



def test_EoS_for_ccsdt(monkeypatch):
    output_dir = Path('test_logs/EoS/ccsdt')
    if output_dir.is_dir():
        shutil.rmtree(output_dir)
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['build_equation_of_state', 'tests/thermo_data/data_ccsdt.dat', '-o', 'test_logs/EoS/ccsdt'])
        fast_water_EoS.cli.build_equation_of_state.main()
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['suggest_new_state', 'tests/thermo_data/data_ccsdt.dat', 'test_logs/EoS/ccsdt/EoS.npz', '-o', 'test_logs/EoS/ccsdt'])
        fast_water_EoS.cli.suggest_new_state.main()
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['plot_EoS_with_data', 'tests/thermo_data/data_ccsdt.dat', 'test_logs/EoS/ccsdt/EoS.npz', '-o', 'test_logs/EoS/ccsdt'])
        fast_water_EoS.cli.plot_EoS_with_data.main()



