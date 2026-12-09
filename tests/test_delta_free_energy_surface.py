import sys
import shutil
import fast_water_EoS.cli.build_delta_EoS
from pathlib import Path


def test_delta_EoS_for_spce_against_spce(monkeypatch):
    output_dir = Path('test_logs/delta_EoS/spce_spce')
    if output_dir.is_dir():
        shutil.rmtree(output_dir)
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['build_delta_EoS', 'tests/data_spce.dat', 'test_logs/EoS_spce/EoS.npz', '-o', 'test_logs/delta_EoS/spce_spce'])
        fast_water_EoS.cli.build_delta_EoS.main()


def test_delta_EoS_for_spce_against_iapws(monkeypatch):
    output_dir = Path('test_logs/delta_EoS/spce_iapws')
    if output_dir.is_dir():
        shutil.rmtree(output_dir)
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['build_delta_EoS', 'tests/data_spce.dat', 'iapws', '-o', 'test_logs/delta_EoS/spce_iapws'])
        fast_water_EoS.cli.build_delta_EoS.main()


def test_delta_EoS_for_spce_against_gerg(monkeypatch):
    output_dir = Path('test_logs/delta_EoS/spce_gerg')
    if output_dir.is_dir():
        shutil.rmtree(output_dir)
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['build_delta_EoS', 'tests/data_spce.dat', 'gerg', '-o', 'test_logs/delta_EoS/spce_gerg'])
        fast_water_EoS.cli.build_delta_EoS.main()


def test_delta_EoS_for_spcfw_against_spce(monkeypatch):
    output_dir = Path('test_logs/delta_EoS/spcfw_spce')
    if output_dir.is_dir():
        shutil.rmtree(output_dir)
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['build_delta_EoS', 'tests/data_spcfw.dat', 'test_logs/EoS_spce/EoS.npz', '-o', 'test_logs/delta_EoS/spcfw_spce'])
        fast_water_EoS.cli.build_delta_EoS.main()


def test_delta_EoS_for_ccsdt_against_gerg(monkeypatch):
    output_dir = Path('test_logs/delta_EoS/ccsdt_gerg')
    if output_dir.is_dir():
        shutil.rmtree(output_dir)
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', ['build_delta_EoS', 'tests/data_ccsdt.dat', 'gerg', '-o', 'test_logs/delta_EoS/ccsdt_gerg'])
        fast_water_EoS.cli.build_delta_EoS.main()


