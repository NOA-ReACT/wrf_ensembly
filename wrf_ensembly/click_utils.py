import datetime
from contextlib import nullcontext
import json
import os
import tomllib
import sys
from functools import wraps

import click


def pass_experiment_path(f):
    """
    Passes the `experiment_path` (pathlib.Path) variable from the context to the wrapped
    function, as the first argument.
    """

    @wraps(f)
    def decorated_function(*args, **kwargs):
        ctx = click.get_current_context()
        return f(ctx.obj["experiment_path"], *args, **kwargs)

    return decorated_function


def print_start_end(f):
    """
    Prints a start and end message for the wrapped click command.
    The start message includes date, command name, and arguments.
    The end message includes date, duration, and command name.
    """

    @wraps(f)
    def decorated_function(*args, **kwargs):
        cmd_name = f.__name__.replace("_", "-")
        cmd_args = " ".join(sys.argv[1:])

        start_time = datetime.datetime.now()
        print(f"Starting {cmd_name} at {start_time} with arguments: {cmd_args}")

        timing = nullcontext()
        timing_exp = None
        member = None
        ctx = click.get_current_context(silent=True)
        group = ctx.parent.info_name if ctx is not None and ctx.parent else "command"
        operational = group in (
            "experiment",
            "preprocess",
            "observations",
            "obs-sequence",
            "ensemble",
            "postprocess",
            "diagnostics",
        ) and cmd_name not in (
            "cycle-info",
            "print-variables-to-keep",
            "cycle-summary",
            "info",
        )
        if operational and ctx is not None and ctx.obj and "experiment_path" in ctx.obj:
            path = ctx.obj["experiment_path"]
            config_path = path / "config.toml"
            switches = {}
            for candidate in (config_path, path / "env_config.toml"):
                if candidate.exists():
                    switches.update(
                        tomllib.loads(candidate.read_text()).get("diagnostics", {})
                    )
            if config_path.exists() and switches.get("enabled", False):
                from wrf_ensembly.experiment import Experiment
                from wrf_ensembly.stage_timing import stage
                from wrf_ensembly import utils

                exp = Experiment(path)
                timing_exp = exp
                cycle = kwargs.get("cycle")
                if cycle is None and group not in (
                    "experiment",
                    "preprocess",
                    "observations",
                    "obs-sequence",
                ):
                    cycle = exp.current_cycle_i
                member = kwargs.get("member_i", kwargs.get("member"))
                timing = stage(
                    exp, f"{group}.{cmd_name}", cycle, member=member, kind="command"
                )
                if (
                    group == "ensemble"
                    and cmd_name == "advance-member"
                    and member is not None
                ):
                    directives = (
                        exp.cfg.slurm.directives.default
                        | exp.cfg.slurm.directives.advance_model
                    )
                    resources = {
                        "requested_mpi_ranks": int(
                            kwargs.get("cores") or os.environ.get("SLURM_NTASKS", "1")
                        ),
                        "configured_mpi_ranks": int(directives.get("ntasks", 1)),
                        "requested_cpus_per_task": int(
                            directives.get("cpus-per-task", 1)
                        ),
                        "allocated_ntasks": os.environ.get("SLURM_NTASKS"),
                        "allocated_nodes": os.environ.get("SLURM_JOB_NUM_NODES"),
                        "job_id": os.environ.get("SLURM_JOB_ID"),
                    }
                    utils.atomic_write_text(
                        exp.paths.status
                        / "wrf_resources"
                        / f"cycle_{cycle:03d}_member_{member:03d}.json",
                        json.dumps(resources),
                    )
        try:
            with timing:
                result = f(*args, **kwargs)
        finally:
            if (
                timing_exp is not None
                and member is None
                and group in ("ensemble", "postprocess", "diagnostics")
            ):
                from wrf_ensembly.stage_timing import export_timings

                export_timings(timing_exp)

        end_time = datetime.datetime.now()
        duration = (end_time - start_time).total_seconds() // 60
        print(f"Finished {cmd_name} at {end_time}. Duration: {duration} min")

        return result

    return decorated_function


class GroupWithStartEndPrint(click.Group):
    """
    A custom click group that prints start and end messages for each command.
    """

    def command(self, *args, **kwargs):
        # Get the decorator from the original command
        decorator = super(GroupWithStartEndPrint, self).command(*args, **kwargs)

        # Return a wrapper that applies our custom decorator
        def wrapper(f):
            # First apply the standard command decorator
            cmd = decorator(print_start_end(f))

            return cmd

        return wrapper
