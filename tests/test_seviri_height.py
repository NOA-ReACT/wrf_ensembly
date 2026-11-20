from pathlib import Path
from types import SimpleNamespace

import netCDF4
import numpy as np
import pandas as pd
import pytest

from wrf_ensembly import config
from wrf_ensembly.observations import seviri_errors
from wrf_ensembly.observations.seviri_height import (
    highest_member_pressure,
    member_pressures,
    transmission_pressure,
)


def test_gas_and_cloud_both_required_and_log_pressure_interpolation():
    # Neither individual term crosses 0.5; their product does.
    p = transmission_pressure([10000, 40000], [1, 0.6], [1, 0.6])
    assert p == pytest.approx(np.exp(np.log(10000) + (0.5 / 0.64) * np.log(4)))


def test_clear_cloud_term_and_exact_crossing():
    assert (
        transmission_pressure([10000, 30000, 80000], [1, 0.5, 0.1], [1, 1, 1]) == 30000
    )


@pytest.mark.parametrize(
    "p,g,c",
    [
        ([10000, 40000], [1, 0.7], [1, 1]),  # no crossing
        ([10000, 40000], [0.4, 0.1], [1, 1]),  # above model top
        ([40000, 10000], [1, 0.1], [1, 1]),  # reversed pressures
        ([10000, 10000], [1, 0.1], [1, 1]),
        ([10000, 40000], [1, np.nan], [1, 1]),
        ([10000, 40000], [1, 0.1], [1, -1]),
        ([10000, 20000, 40000], [1, 0.1, 0.2], [1, 1, 1]),
    ],
)
def test_invalid_profile_aborts(p, g, c):
    with pytest.raises(ValueError):
        transmission_pressure(p, g, c)


def test_minimum_not_mean_and_changes_with_members():
    assert np.array_equal(
        highest_member_pressure([[30000, 50000], [20000, 60000]]), [20000, 50000]
    )
    with pytest.raises(ValueError):
        highest_member_pressure([[30000], [np.nan]])


def test_metadata_join_ignores_call_order_and_rejects_missing_or_duplicate_levels():
    obs = pd.DataFrame(dict(metadata_key=[9, 2], sat_id=[3, 3], channel=[5, 6]))
    rows = pd.DataFrame(
        [
            (2, 3, 6, 2, 50000, 0.5, 1),
            (9, 3, 5, 1, 10000, 1, 1),
            (2, 3, 6, 1, 10000, 1, 1),
            (9, 3, 5, 2, 30000, 0.5, 1),
        ],
        columns=[
            "metadata_key",
            "sat_id",
            "channel",
            "level",
            "pressure_Pa",
            "gas_transmission",
            "cloud_transmission",
        ],
    )
    assert np.array_equal(member_pressures(rows, obs), [30000, 50000])
    for invalid in [rows.iloc[:2], pd.concat([rows, rows.iloc[:1]])]:
        with pytest.raises(ValueError):
            member_pressures(invalid, obs)


def hook_fixture(tmp_path, monkeypatch, bad=False):
    obs = tmp_path / "obs"
    obs.mkdir()
    base = obs / "cycle_000.base.obs_seq"
    base.write_bytes(b"immutable observations")
    initial = pd.DataFrame(
        dict(
            index=[1, 2],
            kind=["MSG_3_SEVIRI_TB"] * 2,
            sat_id=[3, 3],
            channel=[5, 6],
            observed=[240.0, 250.0],
            truth=[-888888.0, -888888.0],
            qc=[0.0, 0.0],
            variance=[36.0, 36.0],
            longitude=[20.0, 21.0],
            latitude=[37.0, 38.0],
            vertical=[30000.0, 50000.0],
            day=[154377, 154377],
            second=[10500, 10500],
            sat_az=[180.0, 180.0],
            sat_ze=[45.0, 45.0],
            metadata_key=[1, 2],
            which_vert=[2, 2],
        )
    )
    for exe in ["perfect_model_obs", "seviri_obs_errors"]:
        (tmp_path / exe).write_bytes(b"executable identity")
    from datetime import datetime, timezone

    end = datetime(2023, 9, 3, 3, tzinfo=timezone.utc)
    for m in range(2):
        folder = tmp_path / f"member_{m:02d}"
        folder.mkdir()
        with netCDF4.Dataset(folder / "wrfout_d01_2023-09-03_03:00:00", "w") as nc:
            nc.USE_THETA_M = 0
            nc.createDimension("Time", 1)
            nc.createDimension("DateStrLen", 19)
            nc.createVariable("Times", "S1", ("Time", "DateStrLen"))[:] = np.array(
                list("2023-09-03_03:00:00"), dtype="S1"
            )[None, :]
    cfg = SimpleNamespace(
        observations=SimpleNamespace(
            seviri_errors=config.SeviriErrorsConfig(
                enabled=True, flow_dependent_pressure=True
            )
        ),
        directories=SimpleNamespace(dart_bin=tmp_path),
        assimilation=SimpleNamespace(n_members=2),
        extra_dart_files=[],
        dart_namelist={
            "model_nml": {},
            "obs_def_rttov_nml": {"add_clouds": True},
            "perfect_model_obs_nml": {},
        },
    )
    exp = SimpleNamespace(
        cfg=cfg,
        cycles=[SimpleNamespace(end=end)],
        paths=SimpleNamespace(
            obs=obs,
            scratch_forecasts_path=lambda cycle, member: (
                tmp_path / f"member_{member:02d}"
            ),
        ),
    )
    frames = {}

    def run(command, cwd):
        if Path(command[0]).name == "perfect_model_obs" and cwd.name.endswith("_all"):
            m = int(cwd.name.split("_")[1])
            rows = []
            for key in [1, 2]:
                for level, pressure, gas in [
                    (1, 10000, 1),
                    (2, 30000 - 10000 * m, 0.5),
                ]:
                    rows.append(
                        (key, 3, key + 4, level, pressure, 0.9 if bad else gas, 1)
                    )
            pd.DataFrame(
                rows,
                columns=[
                    "metadata_key",
                    "sat_id",
                    "channel",
                    "level",
                    "pressure_Pa",
                    "gas_transmission",
                    "cloud_transmission",
                ],
            ).to_csv(cwd / "seviri_transmission.csv", index=False)
        elif len(command) > 1 and command[1] in ("patch-height", "patch"):
            rows = np.loadtxt(command[4])
            patched = initial.copy()
            patched["variance"] = rows[:, 1]
            if command[1] == "patch-height":
                patched["vertical"] = rows[:, 2]
            frames[str(command[3])] = patched
            Path(command[3]).write_text(patched.to_csv(index=False))

    def inspect(helper, sequence, cwd, name):
        if name == "checked":
            return frames[str(sequence)]
        result = initial.copy()
        if name == "truth":
            result["truth"] = (
                [238.0, 248.0] if cwd.name.endswith("_clear") else [237.0, 247.0]
            )
        return result

    monkeypatch.setattr(seviri_errors, "_run", run)
    monkeypatch.setattr(seviri_errors, "_inspect", inspect)
    return exp, base


def test_hook_updates_both_fields_and_reruns_from_original(tmp_path, monkeypatch):
    exp, base = hook_fixture(tmp_path, monkeypatch)
    original = base.read_bytes()
    seviri_errors.update_errors(exp, 0)
    target = exp.paths.obs / "cycle_000.obs_seq"
    first = target.read_bytes()
    # An invalid previously adjusted file must never become the next input.
    target.write_bytes(b"previous adjustment is not input")
    seviri_errors.update_errors(exp, 0)
    assert target.read_bytes() == first
    assert base.read_bytes() == original
    diagnostics = pd.read_csv(exp.paths.obs / "cycle_000.errors.csv")
    assert diagnostics.updated_pressure_Pa.eq(20000).all()
    assert diagnostics.vertical.tolist() == [30000, 50000]
    assert diagnostics.updated_variance_K2.ne(36).all()


def test_bad_height_does_not_replace_existing_observations(tmp_path, monkeypatch):
    exp, base = hook_fixture(tmp_path, monkeypatch, bad=True)
    target = exp.paths.obs / "cycle_000.obs_seq"
    target.write_bytes(b"preserve previous complete output")
    with pytest.raises(ValueError, match="not bracketed"):
        seviri_errors.update_errors(exp, 0)
    assert target.read_bytes() == b"preserve previous complete output"
    assert base.read_bytes() == b"immutable observations"
    assert not (exp.paths.obs / "cycle_000.errors.json").exists()


def test_patch_identity_allows_coordinate_roundoff_only():
    original = pd.DataFrame(
        dict(
            longitude=[21.123456789],
            latitude=[37.123456789],
            observed=[240.0],
            variance=[36.0],
            vertical=[30000.0],
            metadata_key=[1],
            which_vert=[2],
        )
    )
    checked = original.copy()
    checked["variance"] = 20.0
    checked["vertical"] = 20000.0
    checked["longitude"] += 1e-14
    checked["latitude"] -= 1e-14
    seviri_errors.validate_patched_identity(original, checked, ["variance", "vertical"])
    for column, value in [
        ("longitude", 21.123456790),
        ("latitude", np.nan),
        ("observed", 240.0000000001),
        ("metadata_key", 2),
        ("which_vert", 3),
    ]:
        bad = checked.copy()
        bad[column] = value
        with pytest.raises(ValueError):
            seviri_errors.validate_patched_identity(
                original, bad, ["variance", "vertical"]
            )
    with pytest.raises(ValueError):
        seviri_errors.validate_patched_identity(original, checked, ["variance"])
