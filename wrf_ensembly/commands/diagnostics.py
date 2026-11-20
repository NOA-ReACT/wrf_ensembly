"""Regenerate diagnostic products without changing forecast/filter state."""

import click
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
