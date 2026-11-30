from copy import deepcopy
from types import SimpleNamespace

import netCDF4
import numpy as np
import pytest

from wrf_ensembly.experiment.frozen_fields import prepare_frozen_fields


def inputs(tmp_path):
    fields = ['QICE', 'QSNOW', 'CLDFRA']
    table = []
    for name in fields:
        table.extend([name, f'QTY_{name}', f'TYPE_{name}',
                      'NO_COPY_BACK' if name == 'CLDFRA' else 'UPDATE', '999'])
    cfg = SimpleNamespace(assimilation=SimpleNamespace(
        frozen_state_variables=['CLDFRA'], state_variables=['QICE', 'QSNOW'],
        use_inflation=True))
    nml = {'model_nml': {'wrf_state_variables': table}, 'assim_tools_nml': {},
           'obs_kind_nml': {'assimilate_these_obs_types': ['MSG_3_SEVIRI_TB']},
           'filter_nml': {'inf_flavor': [2, 0], 'inf_initial': [1.2, 1.0],
                          'inf_sd_initial': [0.6, 0.0]}}
    template = tmp_path / 'prior.nc'
    with netCDF4.Dataset(template, 'w') as nc:
        nc.createDimension('x', 2)
        for name in fields + ['QNSNOW']:
            nc.createVariable(name, 'f8', ('x',))[:] = [0.1, 0.3]
    return cfg, nml, template


def test_initial_inflation_and_impact_mask(tmp_path):
    cfg, nml, template = inputs(tmp_path)
    before = template.read_bytes()
    prepare_frozen_fields(cfg, nml, tmp_path, template)
    for statistic, expected, frozen in [('mean', 1.2, 1), ('sd', 0.6, 0)]:
        with netCDF4.Dataset(tmp_path / f'input_priorinf_{statistic}.nc') as nc:
            assert np.all(nc['QSNOW'][:] == expected)
            assert np.all(nc['CLDFRA'][:] == frozen)
    assert nml['filter_nml']['inf_initial_from_restart'] == [True, False]
    assert nml['filter_nml']['inf_sd_initial_from_restart'] == [True, False]
    assert (tmp_path / 'frozen_obs_impact.txt').read_text() == (
        'MSG_3_SEVIRI_TB QTY_CLDFRA 0.0\n')
    assert template.read_bytes() == before
    assert not list(tmp_path.glob('.frozen-*'))


def test_restart_mask_does_not_mutate_archive_and_preserves_active_values(tmp_path):
    cfg, nml, template = inputs(tmp_path)
    archive = tmp_path / 'archive'
    archive.mkdir()
    for stat in ['mean', 'sd']:
        source = archive / f'{stat}.nc'
        source.write_bytes(template.read_bytes())
        (tmp_path / f'input_priorinf_{stat}.nc').symlink_to(source)
    before = {p: p.read_bytes() for p in archive.iterdir()}
    nml['filter_nml'].update(inf_initial_from_restart=[True, False],
                             inf_sd_initial_from_restart=[True, False])
    for _ in range(2):
        local = deepcopy(nml)
        prepare_frozen_fields(cfg, local, tmp_path, template)
        with netCDF4.Dataset(tmp_path / 'input_priorinf_mean.nc') as nc:
            assert np.allclose(nc['QSNOW'][:], [0.1, 0.3])
            assert np.all(nc['CLDFRA'][:] == 1)
        assert not (tmp_path / 'input_priorinf_mean.nc').is_symlink()
    assert all(p.read_bytes() == data for p, data in before.items())


def test_active_copyback_field_cannot_be_frozen(tmp_path):
    cfg, nml, template = inputs(tmp_path)
    nml['model_nml']['wrf_state_variables'][-2] = 'UPDATE'
    with pytest.raises(ValueError, match='NO_COPY_BACK'):
        prepare_frozen_fields(cfg, nml, tmp_path, template)
    assert not list(tmp_path.glob('input_*inf*'))


def test_dart_restart_omits_frozen_fields(tmp_path):
    cfg, nml, template = inputs(tmp_path)
    archive = tmp_path / 'archive'
    archive.mkdir()
    for stat in ['mean', 'sd']:
        source = archive / f'{stat}.nc'
        with netCDF4.Dataset(source, 'w') as nc:
            nc.createDimension('x', 2)
            for name in ['QICE', 'QSNOW']:
                nc.createVariable(name, 'f8', ('x',))[:] = [1.3, 1.7]
        (tmp_path / f'input_priorinf_{stat}.nc').symlink_to(source)
    before = {p: p.read_bytes() for p in archive.iterdir()}
    nml['filter_nml'].update(inf_initial_from_restart=[True, False],
                             inf_sd_initial_from_restart=[True, False])
    for _ in range(2):
        prepare_frozen_fields(cfg, deepcopy(nml), tmp_path, template)
        for stat, neutral in [('mean', 1), ('sd', 0)]:
            with netCDF4.Dataset(tmp_path / f'input_priorinf_{stat}.nc') as nc:
                assert np.array_equal(nc['QSNOW'][:], [1.3, 1.7])
                assert np.array_equal(nc['QICE'][:], [1.3, 1.7])
                assert np.all(nc['CLDFRA'][:] == neutral)
                assert nc['CLDFRA'].dimensions == ('x',)
    assert all(p.read_bytes() == data for p, data in before.items())
    assert not list(tmp_path.glob('.frozen-*'))


@pytest.mark.parametrize('inflation_disabled', [False, True])
def test_restart_missing_active_inflation_is_rejected(tmp_path, inflation_disabled):
    cfg, nml, template = inputs(tmp_path)
    if inflation_disabled:
        cfg.assimilation.inflation_disabled_state_variables = ['QICE']
    for stat in ['mean', 'sd']:
        with netCDF4.Dataset(tmp_path / f'input_priorinf_{stat}.nc', 'w') as nc:
            nc.createDimension('x', 2)
    nml['filter_nml'].update(inf_initial_from_restart=[True, False],
                             inf_sd_initial_from_restart=[True, False])
    before = (tmp_path / 'input_priorinf_mean.nc').read_bytes()
    with pytest.raises(ValueError, match='Missing inflation/template field QICE'):
        prepare_frozen_fields(cfg, nml, tmp_path, template)
    assert (tmp_path / 'input_priorinf_mean.nc').read_bytes() == before
    assert not list(tmp_path.glob('.frozen-*'))


def test_uniform_inflation_rejected(tmp_path):
    cfg, nml, template = inputs(tmp_path)
    nml['filter_nml']['inf_flavor'] = [3, 0]
    with pytest.raises(ValueError, match='spatial inflation'):
        prepare_frozen_fields(cfg, nml, tmp_path, template)


def test_unused_option_is_noop(tmp_path):
    cfg, nml, template = inputs(tmp_path)
    cfg.assimilation.frozen_state_variables = []
    before = deepcopy(nml)
    prepare_frozen_fields(cfg, nml, tmp_path, template)
    assert nml == before


@pytest.mark.parametrize('flavor', [2, 5])
def test_inflation_disabled_fields_keep_observation_updates(tmp_path, flavor):
    cfg, nml, template = inputs(tmp_path)
    cfg.assimilation.frozen_state_variables = []
    cfg.assimilation.inflation_disabled_state_variables = ['QSNOW']
    nml['filter_nml']['inf_flavor'] = [flavor, flavor]
    # Inflation-only controls must preserve an independently configured impact table.
    nml['assim_tools_nml'] = {
        'adjust_obs_impact': True, 'obs_impact_filename': 'custom.txt'}
    before = deepcopy(nml)
    template_bytes = template.read_bytes()
    prepare_frozen_fields(cfg, nml, tmp_path, template)
    assert nml['model_nml'] == before['model_nml']
    assert nml['assim_tools_nml'] == before['assim_tools_nml']
    assert cfg.assimilation.state_variables == ['QICE', 'QSNOW']
    assert not (tmp_path / 'frozen_obs_impact.txt').exists()
    for side in ['prior', 'post']:
        for stat, neutral, expected in [('mean', 1, 1.2 if side == 'prior' else 1),
                                        ('sd', 0, 0.6 if side == 'prior' else 0)]:
            with netCDF4.Dataset(tmp_path / f'input_{side}inf_{stat}.nc') as nc:
                assert np.all(nc['QSNOW'][:] == neutral)
                assert np.all(nc['QICE'][:] == expected)
    assert template.read_bytes() == template_bytes


def test_inflation_disabled_restart_mask_is_repeatable_and_private(tmp_path):
    cfg, nml, template = inputs(tmp_path)
    cfg.assimilation.inflation_disabled_state_variables = ['QSNOW']
    archive = tmp_path / 'archive'
    archive.mkdir()
    for stat in ['mean', 'sd']:
        source = archive / f'{stat}.nc'
        source.write_bytes(template.read_bytes())
        (tmp_path / f'input_priorinf_{stat}.nc').symlink_to(source)
    original = {p: p.read_bytes() for p in archive.iterdir()}
    nml['filter_nml'].update(inf_flavor=[5, 0],
                             inf_initial_from_restart=[True, False],
                             inf_sd_initial_from_restart=[True, False])
    for _ in range(2):
        prepare_frozen_fields(cfg, deepcopy(nml), tmp_path, template)
        for stat, neutral in [('mean', 1), ('sd', 0)]:
            with netCDF4.Dataset(tmp_path / f'input_priorinf_{stat}.nc') as nc:
                assert np.all(nc['QSNOW'][:] == neutral)
                assert np.all(nc['CLDFRA'][:] == neutral)
                assert np.array_equal(nc['QICE'][:], [0.1, 0.3])
        assert 'QTY_QSNOW' not in (tmp_path / 'frozen_obs_impact.txt').read_text()
    assert all(p.read_bytes() == data for p, data in original.items())


@pytest.mark.parametrize('name', ['UNKNOWN', 'CLDFRA'])
def test_inflation_disabled_field_requires_active_update_entry(tmp_path, name):
    cfg, nml, template = inputs(tmp_path)
    cfg.assimilation.inflation_disabled_state_variables = [name]
    with pytest.raises(ValueError, match='present with UPDATE'):
        prepare_frozen_fields(cfg, nml, tmp_path, template)
    assert not list(tmp_path.glob('input_*inf*'))


def test_inflation_disabled_field_requires_analysis_copyback(tmp_path):
    cfg, nml, template = inputs(tmp_path)
    cfg.assimilation.inflation_disabled_state_variables = ['QSNOW']
    cfg.assimilation.state_variables.remove('QSNOW')
    with pytest.raises(ValueError, match='copied into analysis'):
        prepare_frozen_fields(cfg, nml, tmp_path, template)


def test_snow_restart_update_preserves_number_and_cloud_fraction(tmp_path):
    from wrf_ensembly.restart import write_state

    paths = [tmp_path / 'restart.nc', tmp_path / 'analysis.nc']
    for path in paths:
        with netCDF4.Dataset(path, 'w') as nc:
            nc.createDimension('Time', 1)
            nc.createDimension('DateStrLen', 19)
            nc.createDimension('x', 2)
            times = nc.createVariable('Times', 'S1', ('Time', 'DateStrLen'))
            times[:] = np.array(list('2023-09-03_03:00:00'), dtype='S1')[None, :]
            for name in ['QSNOW', 'QNSNOW', 'CLDFRA']:
                nc.createVariable(name, 'f8', ('Time', 'x'))[:] = (
                    [0.2, 0.3] if path == paths[0] else [0.4, 0.5])
    with netCDF4.Dataset(paths[0], 'r+') as rst, netCDF4.Dataset(paths[1]) as ana:
        assert write_state(rst, ana, ['QSNOW']) == ['QSNOW']
        assert np.allclose(rst['QSNOW'][:], [[0.4, 0.5]])
        for name in ['QNSNOW', 'CLDFRA']:
            assert np.allclose(rst[name][:], [[0.2, 0.3]])
