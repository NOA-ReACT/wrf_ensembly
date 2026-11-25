"""Regenerate diagnostic products without changing forecast/filter state."""

import click
from pathlib import Path
from wrf_ensembly.click_utils import GroupWithStartEndPrint, pass_experiment_path
from wrf_ensembly.console import logger
from wrf_ensembly.experiment import Experiment
from wrf_ensembly.cycle_diagnostics import run_cycle_diagnostics


@click.group(name="diagnostics", cls=GroupWithStartEndPrint)
def diagnostics_cli():
    """Generate configured cycle diagnostics from retained data."""


@diagnostics_cli.command()
@click.option("--cycle", required=True, type=int)
@pass_experiment_path
def run(experiment_path, cycle):
    logger.setup("diagnostics-run", experiment_path)
    exp = Experiment(experiment_path)
    if not exp.cfg.diagnostics.enabled:
        raise click.ClickException(
            "Enable [diagnostics] before running automatic diagnostics"
        )
    if not 0 <= cycle < len(exp.cycles):
        raise click.BadParameter("Cycle outside configured schedule")
    run_cycle_diagnostics(exp, cycle)


def _review_arguments(exp, first, last, output):
    if not 0 <= first <= last < len(exp.cycles):
        raise click.BadParameter("Cycle range outside configured schedule")
    if output.exists() and any(output.iterdir()):
        raise click.BadParameter(
            "Output directory must be new or empty; retained products are not overwritten"
        )


@click.command()
@click.option("--first-cycle", required=True, type=int)
@click.option("--last-cycle", required=True, type=int)
@click.option(
    "--output-dir", required=True, type=click.Path(path_type=Path, file_okay=False)
)
@pass_experiment_path
def review(experiment_path, first_cycle, last_cycle, output_dir):
    """Review retained cycles in a separate directory without updating markers."""
    import numpy as np
    import pandas as pd
    from wrf_ensembly.cycle_diagnostics import (
        observation_products,
        inflation_products,
        load_state_files,
        state_products,
        write_csv,
        save_figure,
    )
    from wrf_ensembly.plotting import plot_cycle_consistency_timeseries

    exp = Experiment(experiment_path)
    _review_arguments(exp, first_cycle, last_cycle, output_dir)
    tables = []
    for cycle in range(first_cycle, last_cycle + 1):
        target = output_dir / f"cycle_{cycle:03d}"
        target.mkdir(parents=True, exist_ok=True)
        tables.append(observation_products(exp, cycle, target))
        files = load_state_files(exp, cycle)
        state_products(exp, cycle, target, files)
        pressure = np.asarray(
            files[("forecast", "mean")].air_pressure.isel(t=-1)
        ).squeeze()
        inflation_products(exp, cycle, target, pressure)
    table = pd.concat(tables, ignore_index=True)
    write_csv(table, output_dir / "observation_statistics.csv")
    save_figure(
        plot_cycle_consistency_timeseries(table[table.regime == "all"]),
        output_dir / "consistency.png",
    )


@click.command()
@click.option("--first-cycle", required=True, type=int)
@click.option("--last-cycle", required=True, type=int)
@click.option(
    "--output-dir", required=True, type=click.Path(path_type=Path, file_okay=False)
)
@click.option(
    "--distance-edges-km",
    default="0,27,54,81,108,162",
    show_default=True,
    help="Comma-separated distance-bin edges; bins are (lower, upper].",
)
@pass_experiment_path
def correlations(
    experiment_path, first_cycle, last_cycle, output_dir, distance_edges_km
):
    """Offline per-cycle spatial and colocated interchannel residual diagnostics."""
    from wrf_ensembly.residual_correlations import run_correlations

    exp = Experiment(experiment_path)
    _review_arguments(exp, first_cycle, last_cycle, output_dir)
    try:
        edges = [float(x) for x in distance_edges_km.split(",")]
    except ValueError as exc:
        raise click.BadParameter(
            "Distance edges must be comma-separated numbers"
        ) from exc
    run_correlations(exp, first_cycle, last_cycle, output_dir, edges)


# Offline commands deliberately bypass automatic stage-timing writes.
diagnostics_cli.add_command(review)
diagnostics_cli.add_command(correlations)
