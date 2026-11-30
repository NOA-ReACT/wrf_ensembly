"""Cycle diagnostics: native outputs and existing statistics/plots, no model runs."""

from dataclasses import asdict
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from wrf_ensembly import utils
from wrf_ensembly.diagnostics import read_obs_seq_nc, compute_cycle_consistency
from wrf_ensembly.plotting import (
    generate_filter_stats_plots,
    plot_cycle_consistency_timeseries,
    plot_forecast_vs_analysis,
    _interp_to_pressure_level,
)
from wrf_ensembly.seviri_metadata import (
    attach_error_predictor,
    attach_model_cloud_classification,
)
from wrf_ensembly.stage_timing import stage, export_timings
from wrf_ensembly.wrf import get_wrf_cartopy_crs


def native_inspect(exp, sequence, target):
    helper = exp.cfg.directories.dart_bin / "seviri_obs_errors"
    # No mutation of DART's shared work files and no new stdout log archive.
    result = subprocess.run(
        [str(helper), "inspect", str(sequence.resolve()), str(target.resolve())],
        cwd=exp.paths.dart_work_dir,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(
            f"SEVIRI metadata inspection failed: {result.stdout[-2000:]} {result.stderr[-2000:]}"
        )


def retain_prior_stats(exp, cycle):
    """Copy only already-produced inflated-prior means/spread, never member files."""
    dest = exp.paths.data_diag / f"cycle_{cycle:03d}" / "inflated_prior"
    dest.mkdir(parents=True, exist_ok=True)
    for statistic in ("mean", "sd"):
        files = list(exp.paths.dart_work_dir.glob(f"preassim_{statistic}*.nc"))
        if not files:
            raise FileNotFoundError(
                f"No DART preassim {statistic} output for cycle {cycle}"
            )
        for source in files:
            shutil.copyfile(source, dest / source.name)


def archive_metadata(exp, cycle):
    source = exp.paths.data_diag / f"cycle_{cycle}.obs_seq.final"
    target = exp.paths.data_diag / f"cycle_{cycle}.metadata.csv"
    # Metadata labels are required for our SEVIRI quantities only. Other
    # experiment types keep their ordinary observation diagnostic path.
    types = exp.cfg.dart_namelist.get("obs_kind_nml", {}).get(
        "assimilate_these_obs_types", []
    )
    if any("SEVIRI" in t for t in types):
        native_inspect(exp, source, target)


def save_figure(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)


def write_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    utils.atomic_write_text(path, frame.to_csv(index=False))


def metric_row(frame, cycle, group, regime="all"):
    row = asdict(compute_cycle_consistency(frame, cycle, group))
    row["regime"] = regime
    # Native computation reports QC 0/4/7; also retain every actual code.
    for code in range(9):
        row[f"n_qc{code}"] = int((frame.dart_qc == code).sum())
    row["accepted_fraction"] = row["n_assim"] / len(frame) if len(frame) else np.nan
    row["mean_posterior_spread"] = frame.loc[
        frame.dart_qc == 0, "posterior_spread"
    ].mean()
    return row


def observation_products(exp, cycle, output):
    df = read_obs_seq_nc(exp.paths.data_diag / f"cycle_{cycle}.nc")
    seviri = df.obs_type.str.contains("SEVIRI").any()
    if seviri and "obs_group" not in df:
        raise ValueError(
            "SEVIRI channel metadata is required, not pooled observation types"
        )
    errors_path = exp.paths.obs / f"cycle_{cycle:03d}.errors.csv"
    if seviri:
        errors = pd.read_csv(errors_path)
        df = attach_error_predictor(df, errors)
        classified = attach_model_cloud_classification(
            df,
            errors,
            exp.cfg.diagnostics.model_clear_threshold_K,
            exp.cfg.diagnostics.model_clear_quantile,
        )
        if classified is None:
            (output / "model_cloud_availability.txt").write_text(
                "Model-only classification unavailable: missing retained member clear/all-sky calculations.\n"
            )
        else:
            df = classified
    group_col = "obs_group" if "obs_group" in df else "obs_type"
    rows = []
    for group, frame in df.groupby(group_col):
        folder = output / "observations" / group.replace(" ", "_")
        folder.mkdir(parents=True, exist_ok=True)
        generate_filter_stats_plots(
            frame, folder, group, proj=get_wrf_cartopy_crs(exp.cfg.domain_control)
        )
        rows.append(metric_row(frame, cycle, group))
        if seviri:
            edges = [*exp.cfg.diagnostics.cloud_impact_bin_edges, np.inf]
            binned = frame.assign(
                regime=pd.cut(frame.cloud_impact_K, edges, right=False)
            )
            for regime, selected in binned.groupby("regime", observed=False):
                rows.append(metric_row(selected, cycle, group, str(regime)))
            if "model_cloud_class" in frame:
                for name, selected in frame.groupby("model_cloud_class"):
                    rows.append(metric_row(selected, cycle, group, name))
            # Error/height distributions and geographic coverage are lightweight
            # presentations of existing error-model/RTTOV outputs.
            fig, axes = plt.subplots(2, 2, figsize=(11, 8))
            for ax, field, title in zip(
                axes.flat,
                ["obs_std", "z", "cloud_impact_K", "dart_qc"],
                [
                    "Assigned error (K)",
                    "Localization pressure (Pa)",
                    "Cloud impact (K)",
                    "DART QC",
                ],
            ):
                ax.hist(frame[field].dropna(), bins=24)
                ax.set_title(title)
            fig.suptitle(group)
            save_figure(fig, folder / "error_height_qc_distributions.png")
            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            for ax, field, title in zip(
                axes,
                ["obs_std", "z", "dart_qc"],
                ["Assigned error (K)", "Localization pressure (Pa)", "DART QC"],
            ):
                image = ax.scatter(frame.longitude, frame.latitude, c=frame[field], s=4)
                fig.colorbar(image, ax=ax)
                ax.set_title(title)
                ax.set_xlabel("Longitude")
                ax.set_ylabel("Latitude")
            save_figure(fig, folder / "error_height_qc_maps.png")
    table = pd.DataFrame(rows)
    write_csv(table, output / "observation_statistics.csv")
    if seviri:
        for group, selected in table[table.regime.str.startswith("[")].groupby(
            "obs_type"
        ):
            fig, axes = plt.subplots(1, 3, figsize=(14, 4))
            for ax, fields in zip(
                axes,
                [
                    ("omb_rms", "oma_rms"),
                    ("rms_prior_spread", "rms_sigma_o"),
                    ("innovation_variance_ratio", "innovation_variance_ratio_centered"),
                ],
            ):
                for field in fields:
                    ax.plot(
                        selected.regime.astype(str),
                        selected[field],
                        marker="o",
                        label=field,
                    )
                ax.legend(fontsize=7)
                ax.tick_params(axis="x", labelrotation=30)
            fig.suptitle(
                group + " — cloud-impact selection contains the observation departure"
            )
            save_figure(
                fig,
                output
                / "observations"
                / group.replace(" ", "_")
                / "cloud_impact_statistics.png",
            )
    for group, selected in table[table.regime.str.startswith("model-")].groupby(
        "obs_type"
    ):
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        for ax, fields in zip(
            axes.flat,
            [
                ("n_total", "n_assim"),
                ("accepted_fraction",),
                ("omb_mean", "oma_mean"),
                ("omb_rms", "oma_rms"),
                ("rms_sigma_o", "rms_prior_spread"),
                ("innovation_variance_ratio", "innovation_variance_ratio_centered"),
            ],
        ):
            for field in fields:
                ax.plot(selected.regime, selected[field], "o-", label=field)
            ax.legend(fontsize=7)
        fig.suptitle(
            group + " — model-only classification; observed clouds may be missing"
        )
        save_figure(
            fig,
            output
            / "observations"
            / group.replace(" ", "_")
            / "model_cloud_statistics.png",
        )
    return table


def load_state_files(exp, cycle):
    files = {}
    for source, directory in [
        ("forecast", exp.paths.forecast_path(cycle)),
        ("analysis", exp.paths.analysis_path(cycle)),
    ]:
        for statistic in ("mean", "sd"):
            path = directory / f"{source}_{statistic}_cycle_{cycle:03d}.nc"
            if not path.exists():
                raise FileNotFoundError(path)
            with xr.open_dataset(path) as ds:
                files[(source, statistic)] = ds.load()
    return files


def state_products(exp, cycle, output, files):
    config = exp.cfg.plots.forecast_vs_analysis
    analysis = files[("analysis", "mean")]
    time = analysis.t.values[-1]
    selected = {}
    for key, ds in files.items():
        if not (ds.t.values == time).any():
            raise ValueError(f"No matching analysis time in {key}")
        selected[key] = ds.sel(t=time)
    if not config.variables or not config.include_spread:
        raise ValueError(
            "Automatic diagnostics require configured state maps and spread panels"
        )
    for source in ("forecast", "analysis"):
        selected[(source, "sd")] = selected[(source, "sd")].assign(
            air_pressure=selected[(source, "mean")].air_pressure
        )
    for variable in config.variables:
        for source in ("forecast", "analysis"):
            for statistic in ("mean", "sd"):
                if variable.name not in selected[(source, statistic)]:
                    raise KeyError(f"Missing {variable.name} in {source} {statistic}")
        for kind, statistic in [("mean", "mean"), ("spread", "sd")]:
            fig = plot_forecast_vs_analysis(
                selected[("forecast", statistic)],
                selected[("analysis", statistic)],
                variable,
                arrangement=config.arrangement,
                proj=get_wrf_cartopy_crs(exp.cfg.domain_control),
                experiment_name=exp.cfg.metadata.name,
                cycle=cycle,
                time_str=str(time),
                plot_type=kind,
            )
            suffix = (
                f"_p{variable.pressure_level:g}hpa"
                if variable.pressure_level is not None
                else f"_level{variable.level}" if variable.level is not None else ""
            )
            save_figure(
                fig, output / "state_maps" / f"{variable.name}{suffix}_{kind}.png"
            )


def inflation_products(exp, cycle, output, pressure):
    rows = []
    maps = [
        ("QVAPOR", 300),
        ("QVAPOR", 500),
        ("QVAPOR", 700),
        ("QCLOUD", 700),
        ("QICE", 300),
        ("QSNOW", 500),
    ]
    profile_rows = []
    filt = exp.cfg.dart_namelist["filter_nml"]
    datasets = {}
    for stat in ("mean", "sd"):
        path = exp.paths.data_inflation / f"cycle_{cycle:03d}_output_priorinf_{stat}.nc"
        with xr.open_dataset(path) as ds:
            datasets[stat] = ds.load()
    frozen = set(exp.cfg.assimilation.frozen_state_variables)
    # Frozen forward-only fields are omitted from DART inflation outputs.
    # Their forecast state/spread plots remain available independently.
    maps = [(variable, level) for variable, level in maps if variable not in frozen]
    for variable in dict.fromkeys(variable for variable, _ in maps):
        fig, axes = plt.subplots(1, 3, figsize=(14, 6))
        for ax, stat in zip(axes[:2], ("mean", "sd")):
            data = np.asarray(datasets[stat][variable]).squeeze()
            if data.shape != pressure.shape:
                raise ValueError(f"Inflation/pressure grid mismatch for {variable}")
            if not np.isfinite(data).all():
                raise ValueError("Non-finite inflation field")
            quantiles = np.quantile(data, [0.05, 0.5, 0.95])
            rows.append(
                {
                    "cycle": cycle,
                    "variable": variable,
                    "statistic": stat,
                    "q05": quantiles[0],
                    "median": quantiles[1],
                    "q95": quantiles[2],
                    "fraction_sd_floor": (
                        float(np.mean(data <= filt["inf_sd_lower_bound"][0] + 1e-6))
                        if stat == "sd"
                        else np.nan
                    ),
                    "fraction_near_cap": (
                        float(np.mean(data >= 0.99 * filt["inf_upper_bound"][0]))
                        if stat == "mean"
                        else np.nan
                    ),
                    "fraction_deflation": (
                        float(np.mean(data < 1)) if stat == "mean" else np.nan
                    ),
                }
            )
            p = pressure.mean(axis=(1, 2)) / 100
            avg = data.mean(axis=(1, 2))
            quant = np.quantile(data, [0.05, 0.5, 0.95], axis=(1, 2))
            deflation = (data < 1).mean(axis=(1, 2))
            ax.plot(avg, p, label="mean")
            ax.plot(quant[1], p, label="median")
            ax.fill_betweenx(p, quant[0], quant[2], alpha=0.2, label="5–95%")
            # DART filter_mod damps the stored variance multiplier linearly.
            reference = np.nan
            if stat == "mean" and "inf_initial" in filt and "inf_damping" in filt:
                reference = 1 + (filt["inf_initial"][0] - 1) * filt["inf_damping"][
                    0
                ] ** (cycle + 1)
                ax.axvline(
                    reference,
                    linestyle=":",
                    color="black",
                    label="initial-value damping only",
                )
            if stat == "mean":
                axes[2].plot(deflation, p, color="gray")
                axes[2].set_xlim(0, 1)
                axes[2].invert_yaxis()
                axes[2].set_title("Fraction undergoing deflation")
                axes[2].set_ylabel("Forecast mean pressure (hPa)")
            ax.legend(fontsize=6)
            ax.invert_yaxis()
            ax.set_title(f"Inflation {stat}")
            ax.set_ylabel("Forecast mean pressure (hPa)")
            profile_rows.extend(
                {
                    "variable": variable,
                    "statistic": stat,
                    "level": i,
                    "pressure_hPa": pp,
                    "value": val,
                    "q05": quant[0, i],
                    "median": quant[1, i],
                    "q95": quant[2, i],
                    "fraction_deflation": deflation[i] if stat == "mean" else np.nan,
                    "damping_only_reference": reference,
                }
                for i, (pp, val) in enumerate(zip(p, avg))
            )
        fig.suptitle(
            variable + " — damping reference is not evidence of adaptation/convergence",
            fontsize=10,
        )
        fig.subplots_adjust(top=0.88, wspace=0.35)
        save_figure(fig, output / "inflation" / f"{variable}_profiles.png")
    for variable, level in maps:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, stat in zip(axes, ("mean", "sd")):
            data = xr.DataArray(
                np.asarray(datasets[stat][variable]).squeeze(), dims=("z", "y", "x")
            )
            pres = xr.DataArray(pressure, dims=data.dims)
            values = _interp_to_pressure_level(data, pres, level, "z")
            image = ax.imshow(values, origin="lower")
            fig.colorbar(image, ax=ax)
            ax.set_title(f"{variable} inflation {stat} at {level} hPa")
            ax.set_xlabel("Grid x")
            ax.set_ylabel("Grid y")
        save_figure(fig, output / "inflation" / f"{variable}_{level}hPa.png")
    write_csv(pd.DataFrame(rows), output / "inflation_statistics.csv")
    write_csv(pd.DataFrame(profile_rows), output / "inflation_profiles.csv")


def evolution(exp):
    tables = [
        pd.read_csv(p)
        for p in sorted(
            (exp.paths.data_diag / "cycles").glob("cycle_*/observation_statistics.csv")
        )
    ]
    if not tables:
        return
    frame = pd.concat(tables, ignore_index=True)
    frame = frame[frame.regime == "all"].sort_values(["cycle", "obs_type"])
    folder = exp.paths.plots / "diagnostics" / "evolution"
    write_csv(frame, folder / "observation_statistics.csv")
    save_figure(
        plot_cycle_consistency_timeseries(frame, title_suffix=exp.cfg.metadata.name),
        folder / "consistency.png",
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for group, selected in frame.groupby("obs_type"):
        axes[0].plot(selected.cycle, selected.omb_mean, "o-", label=f"{group} O-B")
        axes[0].plot(selected.cycle, selected.oma_mean, "o--", label=f"{group} O-A")
        axes[1].plot(selected.cycle, selected.n_assim, "o-", label=group)
        axes[2].plot(selected.cycle, selected.accepted_fraction, "o-", label=group)
    for ax, title in zip(
        axes, ["Departure bias (K)", "Accepted observations", "Accepted fraction"]
    ):
        ax.set_title(title)
        ax.set_xlabel("Cycle")
        ax.legend(fontsize=6)
    save_figure(fig, folder / "bias_counts_acceptance.png")
    inflation = [
        pd.read_csv(p)
        for p in sorted(
            (exp.paths.data_diag / "cycles").glob("cycle_*/inflation_statistics.csv")
        )
    ]
    if inflation:
        data = pd.concat(inflation, ignore_index=True).sort_values("cycle")
        write_csv(data, folder / "inflation_statistics.csv")
        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        for (variable, statistic), group in data.groupby(["variable", "statistic"]):
            ax = axes.flat[0 if statistic == "mean" else 1]
            ax.plot(group.cycle, group["median"], "o-", label=variable)
            ax.fill_between(group.cycle, group.q05, group.q95, alpha=0.15)
            for ax2, field in zip(
                axes.flat[2:], ["fraction_near_cap", "fraction_sd_floor"]
            ):
                if group[field].notna().any():
                    ax2.plot(group.cycle, group[field], "o-", label=variable)
        for ax, title in zip(
            axes.flat,
            [
                "Inflation mean: median and 5–95%",
                "Inflation SD: median and 5–95%",
                "Fraction near cap",
                "Fraction at SD floor",
            ],
        ):
            ax.set_title(title)
            ax.set_xlabel("Cycle")
            ax.legend(fontsize=6)
        save_figure(fig, folder / "inflation.png")
        fig, ax = plt.subplots()
        for variable, group in data[data.statistic == "mean"].groupby("variable"):
            ax.plot(group.cycle, group.fraction_deflation, "o-", label=variable)
        ax.set_title("Fraction undergoing deflation")
        ax.set_xlabel("Cycle")
        ax.legend()
        save_figure(fig, folder / "deflation.png")
    from wrf_ensembly.validation import EnsembleSpreadAnalysis

    result = EnsembleSpreadAnalysis(
        exp,
        [
            "QVAPOR",
            "QCLOUD",
            "QICE",
            "QSNOW",
            "air_temperature",
            "wind_east",
            "wind_north",
        ],
    ).run()
    if "output_dir" in result:
        for p in Path(result["output_dir"]).glob("*.png"):
            shutil.copyfile(p, folder / f"state_spread_{p.name}")


def _run_cycle_diagnostics(exp, cycle):
    """Publish complete per-cycle data/plots, then atomically mark success."""
    marker = exp.paths.cycle_marker_path(cycle, "diagnostics_complete")
    marker.unlink(missing_ok=True)
    if not exp.cfg.diagnostics.enabled:
        return
    data_root = exp.paths.data_diag / "cycles"
    data_root.mkdir(parents=True, exist_ok=True)
    with stage(exp, "diagnostic_plots", cycle):
        files = load_state_files(exp, cycle)
        # Required for every analysis cycle, even when rerunning diagnostics only.
        if exp.cfg.diagnostics.retain_inflated_prior_stats:
            retained = exp.paths.data_diag / f"cycle_{cycle:03d}" / "inflated_prior"
            if not list(retained.glob("*.nc")):
                raise FileNotFoundError(retained)
        target = data_root / f"cycle_{cycle:03d}"
        with tempfile.TemporaryDirectory(
            prefix=f".cycle_{cycle:03d}-", dir=data_root
        ) as temporary:
            work = Path(temporary)
            observation_products(exp, cycle, work)
            state_products(exp, cycle, work, files)
            pressure = np.asarray(
                files[("forecast", "mean")].air_pressure.isel(t=-1)
            ).squeeze()
            inflation_products(exp, cycle, work, pressure)
            if target.exists():
                shutil.rmtree(target)
            work.rename(target)
        plots = exp.paths.plots / "diagnostics" / f"cycle_{cycle:03d}"
        plots.parent.mkdir(parents=True, exist_ok=True)
        if plots.is_symlink():
            plots.unlink()
        elif plots.exists():
            raise FileExistsError(plots)
        plots.symlink_to(
            os.path.relpath(target, plots.parent), target_is_directory=True
        )
        evolution(exp)
    export_timings(exp)
    utils.atomic_write_text(marker, "complete\n")


def run_cycle_diagnostics(exp, cycle):
    """One serial diagnostic publisher; concurrent member timers remain independent."""
    if not exp.cfg.diagnostics.enabled:
        return
    exp.paths.status.mkdir(parents=True, exist_ok=True)
    claim = exp.paths.status / "diagnostics_running"
    try:
        claim.mkdir()
    except FileExistsError as exc:
        raise RuntimeError(
            "Diagnostic publisher already running; if its job was killed, verify no publisher remains before removing status/diagnostics_running"
        ) from exc
    try:
        _run_cycle_diagnostics(exp, cycle)
    finally:
        claim.rmdir()
        export_timings(exp)
