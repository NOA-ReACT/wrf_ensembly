from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from wrf_ensembly import config, jobfiles
from wrf_ensembly.cycle_diagnostics import run_cycle_diagnostics, retain_prior_stats
from wrf_ensembly.diagnostics import compute_cycle_consistency
from wrf_ensembly.seviri_metadata import align_metadata, attach_error_predictor
from wrf_ensembly.stage_timing import stage, export_timings


def frames():
    time = pd.Timestamp("2023-09-03T03:00:00")
    obs = np.arange(24.0) + 240
    df = pd.DataFrame(
        {
            "obs": obs,
            "obs_type": "MSG_3_SEVIRI_TB",
            "longitude": np.arange(24.0) * 0.01 + 21,
            "latitude": np.arange(24.0) * 0.01 + 37,
            "z": 40000.0,
            "timestamp": time,
            "prior_mean": obs - 2,
            "posterior_mean": obs - 0.5,
            "prior_spread": 2.0,
            "posterior_spread": 1.0,
            "obs_variance": 4.0,
            "obs_std": 2.0,
            "dart_qc": [0] * 11 + [7] + [0] * 11 + [4],
        }
    )
    days = (datetime(2023, 9, 3) - datetime(1601, 1, 1)).days
    meta = pd.DataFrame(
        {
            "index": np.arange(1, 25),
            "observed": obs,
            "kind": "MSG_3_SEVIRI_TB",
            "longitude": df.longitude,
            "latitude": df.latitude,
            "vertical": 40000.0,
            "day": days,
            "second": 10800,
            "channel": [5] * 12 + [6] * 12,
            "sat_id": 3,
            "metadata_key": np.arange(1, 25),
            "cloud_impact_K": np.arange(24.0),
        }
    )
    for member in range(10):
        df[f"member_{member}_prior"] = obs - 2 + (member - 4.5) * 0.3
        df[f"member_{member}_posterior"] = obs - 0.5 + (member - 4.5) * 0.15
    return df, meta


def test_channel_alignment_shuffled_and_ambiguous():
    df, metadata = frames()
    aligned = align_metadata(
        df.iloc[::-1].reset_index(drop=True), metadata.sample(frac=1, random_state=1)
    )
    assert list(aligned.channel) == [6] * 12 + [5] * 12
    joined = attach_error_predictor(aligned, metadata)
    assert list(joined.cloud_impact_K) == list(range(23, -1, -1))
    with pytest.raises(ValueError, match="Ambiguous"):
        align_metadata(
            pd.concat([df, df.iloc[:1]]), pd.concat([metadata, metadata.iloc[:1]])
        )
    with pytest.raises(ValueError, match="match"):
        align_metadata(df, metadata.iloc[:-1])


def test_signed_desroziers_and_empty_qc():
    df, _ = frames()
    df["posterior_mean"] = df.obs + 2
    result = compute_cycle_consistency(df, 0)
    assert result.desroziers_observation_cross_moment < 0
    assert not result.desroziers_nonnegative
    assert np.isnan(result.sigma_o_desroziers)
    df.dart_qc = 7
    assert compute_cycle_consistency(df, 0).n_assim == 0


def test_concurrent_atomic_timings(tmp_path):
    exp = SimpleNamespace(
        cfg=SimpleNamespace(
            diagnostics=config.DiagnosticsConfig(
                enabled=True, record_stage_timings=True, record_wrf_member_timings=True
            ),
            assimilation=SimpleNamespace(n_members=4),
        ),
        paths=SimpleNamespace(
            status=tmp_path / "status", data_diag=tmp_path / "diagnostics"
        ),
        state=SimpleNamespace(get_all_runtime_statistics=lambda: []),
    )

    def member(i):
        with stage(exp, "wrf_integration", 0, member=i):
            pass

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(member, range(4)))
    with pytest.raises(RuntimeError):
        with stage(exp, "filter", 0):
            raise RuntimeError("failure")
    export_timings(exp)
    record = json.loads((exp.paths.data_diag / "cycle_timings.json").read_text())
    assert record["cycles"]["0"]["filter"]["status"] == "failed"
    assert record["cycles"]["0"]["wrf_integration"]["wall_seconds"] >= 0
    with stage(exp, "filter", 0):
        pass
    export_timings(exp)
    record = json.loads((exp.paths.data_diag / "cycle_timings.json").read_text())
    assert record["cycles"]["0"]["filter"]["status"] == "success"
    assert record["cycles"]["0"]["filter"]["failed_attempts"] == 1
    assert (
        len(
            json.loads((exp.paths.data_diag / "wrf_member_timings.json").read_text())[
                "members"
            ]
        )
        == 4
    )


@pytest.fixture
def exp(tmp_path):
    from test_segments_experiment import make_experiment

    exp = make_experiment(tmp_path / "exp")
    exp.paths.dart_work_dir = tmp_path / "dart_work"
    exp.cfg.diagnostics = config.DiagnosticsConfig(
        enabled=True,
        record_stage_timings=True,
        record_wrf_member_timings=True,
        retain_inflated_prior_stats=True,
    )
    exp.cfg.plots.forecast_vs_analysis.include_spread = True
    exp.cfg.plots.forecast_vs_analysis.variables = [
        config.PlotVariableConfig(name=v, pressure_level=p)
        for v, p in [
            ("QVAPOR", 300),
            ("QVAPOR", 500),
            ("QVAPOR", 700),
            ("QCLOUD", 700),
            ("QICE", 300),
            ("QSNOW", 500),
            ("air_temperature", 500),
            ("wind_east", 500),
            ("wind_north", 500),
        ]
    ]
    exp.cfg.dart_namelist["filter_nml"] = {
        "inf_sd_lower_bound": [0.1, 0.0],
        "inf_upper_bound": [50.0, 1.0],
    }
    return exp


def test_slurm_diagnostics_gates_next_and_cleanup(exp):
    exp.paths.jobfiles.mkdir(parents=True, exist_ok=True)
    text = jobfiles.generate_make_analysis_jobfile(
        exp, 0, queue_next_cycle=True
    ).read_text()
    assert "slurm run-experiment" not in text
    text = jobfiles.generate_postprocess_jobfile(
        exp, 0, clean=True, queue_next_cycle=True, run_until=1
    ).read_text()
    assert (
        text.index("postprocess run")
        < text.index("postprocess clean")
        < text.index("slurm run-experiment")
    )
    assert (
        "slurm run-experiment"
        not in jobfiles.generate_postprocess_jobfile(
            exp, 0, queue_next_cycle=True, run_until=0
        ).read_text()
    )


def test_failed_external_process_records_failure(exp):
    import sys
    from wrf_ensembly.external import ExternalProcess, run

    result = run(
        ExternalProcess(
            [sys.executable, "-c", "raise SystemExit(3)"],
            timing=(exp, "observation_conversion", 0),
        )
    )
    assert result.returncode == 3
    export_timings(exp)
    summary = json.loads((exp.paths.data_diag / "cycle_timings.json").read_text())
    assert summary["cycles"]["0"]["observation_conversion"]["status"] == "failed"


def test_cleanup_rejects_incomplete_diagnostics(exp, monkeypatch):
    from click.testing import CliRunner
    from wrf_ensembly.commands import postprocess

    monkeypatch.setattr(postprocess.experiment, "Experiment", lambda path: exp)
    raw = exp.paths.scratch_forecasts_path(0) / "wrfout_test"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text("required recovery input")
    result = CliRunner().invoke(
        postprocess.postprocess_cli,
        ["clean", "--cycle", "0"],
        obj={"experiment_path": exp.paths.experiment_path},
    )
    assert result.exit_code != 0
    assert "incomplete" in result.output
    assert raw.exists()


def test_failed_postprocess_invalidates_previous_checkpoint(exp, monkeypatch):
    from click.testing import CliRunner
    from wrf_ensembly.commands import postprocess

    monkeypatch.setattr(postprocess.experiment, "Experiment", lambda path: exp)

    def fail_pipeline(_):
        raise RuntimeError("broken processor")

    monkeypatch.setattr(
        postprocess.processors, "create_pipeline_from_config", fail_pipeline
    )
    marker = exp.paths.cycle_marker_path(0, "diagnostics_complete")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("complete\n")
    result = CliRunner().invoke(
        postprocess.postprocess_cli,
        ["run", "--cycle", "0"],
        obj={"experiment_path": exp.paths.experiment_path},
    )
    assert result.exit_code != 0
    assert not marker.exists()


def test_diagnostic_config_requires_member_equivalents():
    from importlib import resources

    cfg = config.read_config(
        resources.files("wrf_ensembly.config_templates").joinpath("default.toml"),
        inject_environment=False,
    )
    cfg.diagnostics.enabled = True
    cfg.dart_namelist = {"filter_nml": {"num_output_obs_members": 0}}
    with pytest.raises(ValueError, match="num_output_obs_members"):
        cfg.check()
    cfg.dart_namelist["filter_nml"]["num_output_obs_members"] = (
        cfg.assimilation.n_members
    )
    cfg.check()
    cfg.diagnostics.cloud_impact_bin_edges = [0, 5, 2]
    with pytest.raises(ValueError, match="increase strictly"):
        cfg.check()


def write_synthetic(exp):
    df, metadata = frames()
    copies = [
        "observation",
        "observation error variance",
        "prior ensemble mean",
        "prior ensemble spread",
        "posterior ensemble mean",
        "posterior ensemble spread",
    ]
    columns = [
        "obs",
        "obs_variance",
        "prior_mean",
        "prior_spread",
        "posterior_mean",
        "posterior_spread",
    ]
    for phase in ["prior", "posterior"]:
        copies += [f"{phase} ensemble member {i + 1}" for i in range(10)]
        columns += [f"member_{i}_{phase}" for i in range(10)]
    ds = xr.Dataset(
        {
            "observations": (("copy", "obs"), df[columns].to_numpy().T),
            "CopyMetaData": ("copy", copies),
            "QCMetaData": ("qc_copy", ["DART quality control"]),
            "ObsTypesMetaData": ("ObsTypes", ["MSG_3_SEVIRI_TB"]),
            "obs_type": ("obs", np.ones(len(df))),
            "qc": (("qc_copy", "obs"), [df.dart_qc.to_numpy()]),
            "location": (
                ("locdim", "obs"),
                [df.longitude.to_numpy(), df.latitude.to_numpy(), df.z.to_numpy()],
            ),
            "time": ("obs", df.timestamp.to_numpy()),
        },
        coords={"ObsTypes": [1]},
    )
    exp.paths.data_diag.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(exp.paths.data_diag / "cycle_0.nc")
    metadata.to_csv(exp.paths.data_diag / "cycle_0.metadata.csv", index=False)
    exp.paths.obs.mkdir(exist_ok=True, parents=True)
    metadata.to_csv(exp.paths.obs / "cycle_000.errors.csv", index=False)
    z, y, x = 3, 3, 4
    shape = (1, z, y, x)
    p = np.broadcast_to(
        np.array([80000.0, 50000.0, 20000.0])[None, :, None, None], shape
    )
    arrays = {
        v: (
            ("t", "z", "y", "x"),
            np.ones(shape) * (280 if v == "air_temperature" else 0.001),
        )
        for v in [
            "QVAPOR",
            "QCLOUD",
            "QICE",
            "QSNOW",
            "air_temperature",
            "wind_east",
            "wind_north",
        ]
    }
    arrays["air_pressure"] = (("t", "z", "y", "x"), p)
    for source, path in [
        ("forecast", exp.paths.forecast_path(0)),
        ("analysis", exp.paths.analysis_path(0)),
    ]:
        path.mkdir(parents=True, exist_ok=True)
        for stat in ["mean", "sd"]:
            ds = xr.Dataset(
                arrays,
                coords={
                    "t": [np.datetime64("2023-09-03T03:00")],
                    "z": range(z),
                    "y": np.arange(y) * 9000.0,
                    "x": np.arange(x) * 9000.0,
                },
            )
            if stat == "sd":
                for variable in ds.data_vars:
                    ds[variable] = ds[variable] * 0.1
            ds.to_netcdf(path / f"{source}_{stat}_cycle_000.nc")
    exp.paths.data_inflation.mkdir(parents=True, exist_ok=True)
    for stat, value in [("mean", 1.1), ("sd", 0.3)]:
        xr.Dataset(
            {
                v: (
                    ("Time", "bottom_top", "south_north", "west_east"),
                    np.full(shape, value),
                )
                for v in ["QVAPOR", "QCLOUD", "QICE", "QSNOW", "CLDFRA"]
            }
        ).to_netcdf(exp.paths.data_inflation / f"cycle_000_output_priorinf_{stat}.nc")
    exp.paths.dart_work_dir.mkdir(parents=True, exist_ok=True)
    for stat in ["mean", "sd"]:
        xr.Dataset({"QVAPOR": ("z", [0.001, 0.002, 0.003])}).to_netcdf(
            exp.paths.dart_work_dir / f"preassim_{stat}.nc"
        )
    retain_prior_stats(exp, 0)


def test_netcdf_time_roundoff_preserves_metadata_join(exp):
    from wrf_ensembly.diagnostics import read_obs_seq_nc

    write_synthetic(exp)
    path = exp.paths.data_diag / "cycle_0.nc"
    with xr.open_dataset(path) as source:
        ds = source.load()
    expected = ds.time.values.copy()
    ds["time"] = ds.time + np.timedelta64(1, "us")
    ds.to_netcdf(path, mode="w")
    frame = read_obs_seq_nc(path)
    np.testing.assert_array_equal(frame.timestamp.values, expected)
    assert set(frame.channel) == {5, 6}
    assert len(
        attach_error_predictor(
            frame, pd.read_csv(exp.paths.obs / "cycle_000.errors.csv")
        )
    ) == len(frame)
    ds["time"] = ds.time + np.timedelta64(1, "ms")
    ds.to_netcdf(path, mode="w")
    with pytest.raises(ValueError, match="integer-second"):
        read_obs_seq_nc(path)


def test_synthetic_diagnostic_checkpoint(exp, monkeypatch):
    from cartopy.mpl.geoaxes import GeoAxes

    # Unit test numeric plotting without downloading optional basemap assets.
    monkeypatch.setattr(GeoAxes, "coastlines", lambda *a, **k: None)
    monkeypatch.setattr(GeoAxes, "add_feature", lambda *a, **k: None)
    write_synthetic(exp)
    run_cycle_diagnostics(exp, 0)
    target = exp.paths.data_diag / "cycles/cycle_000"
    assert len(list((target / "state_maps").glob("*.png"))) == 18
    assert len(list((target / "inflation").glob("*.png"))) == 10
    assert len(pd.read_csv(target / "observation_statistics.csv")) == 10
    assert len(list(target.rglob("*.png"))) == 50
    assert len(list((target / "observations").rglob("rank_histogram_*.png"))) == 4
    assert exp.paths.cycle_marker_path(0, "diagnostics_complete").exists()
    first = pd.read_csv(target / "observation_statistics.csv")
    run_cycle_diagnostics(exp, 0)
    pd.testing.assert_frame_equal(
        first, pd.read_csv(target / "observation_statistics.csv")
    )
    (exp.paths.analysis_path(0) / "analysis_sd_cycle_000.nc").unlink()
    with pytest.raises(FileNotFoundError):
        run_cycle_diagnostics(exp, 0)
    assert not exp.paths.cycle_marker_path(0, "diagnostics_complete").exists()


def test_inflation_products_omit_frozen_hydrometeors(exp, tmp_path):
    from wrf_ensembly.cycle_diagnostics import inflation_products

    write_synthetic(exp)
    frozen = ["QCLOUD", "QICE", "QSNOW"]
    exp.cfg.assimilation.frozen_state_variables.extend(frozen)
    # Match DART: forward-only fields are absent from inflation restarts.
    for statistic in ["mean", "sd"]:
        path = exp.paths.data_inflation / f"cycle_000_output_priorinf_{statistic}.nc"
        with xr.open_dataset(path) as dataset:
            active = dataset.drop_vars(frozen).load()
        active.to_netcdf(path)
    pressure = np.broadcast_to(
        np.array([80000., 50000., 20000.])[:, None, None], (3, 3, 4)
    )
    output = tmp_path / "frozen_inflation_products"
    inflation_products(exp, 0, output, pressure)
    for name in ["inflation_statistics.csv", "inflation_profiles.csv"]:
        assert set(pd.read_csv(output / name).variable) == {"QVAPOR"}
    assert (output / "inflation/QVAPOR_profiles.png").is_file()
    assert not list((output / "inflation").glob("QCLOUD*"))
    assert not list((output / "inflation").glob("QICE*"))
    assert not list((output / "inflation").glob("QSNOW*"))
