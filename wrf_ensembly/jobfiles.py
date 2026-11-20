from pathlib import Path
from typing import Any

from wrf_ensembly import experiment, perturbations, templates, utils
from wrf_ensembly.console import logger


def _key_value_to_argument(key: str, value: Any) -> str:
    key = key.replace("_", "-")
    if isinstance(value, bool) and value:
        return f"--{key}" if value else ""
    return f"--{key} {value}"


def _build_command(base_cmd: str, subcommand: str, **kwargs) -> str:
    """
    Helper to construct command strings with consistent formatting.

    Args:
        base_cmd: The base command string the {{subcommand}} placeholder.
        subcommand: The subcommand to be inserted into the base command.
        **kwargs: Additional keyword arguments to be appended as command options (`--key value`). Any underscores in the key will be replaced with hyphens.
    """

    cmd = base_cmd.format(subcommand=subcommand)
    if kwargs:
        cmd += " " + " ".join(_key_value_to_argument(k, v) for k, v in kwargs.items())
    return cmd


def generate_preprocess_jobfile(exp: experiment.Experiment) -> Path:
    """
    Generate a SLURM jobfile to run the preprocessing steps (WPS and real).

    Returns:
        A Path object to the jobfile
    """

    exp.paths.jobfiles.mkdir(parents=True, exist_ok=True)

    base_cmd = f"{exp.cfg.slurm.command_prefix} wrf-ensembly {exp.paths.experiment_path.resolve()} preprocess {{subcommand}}"
    commands = [
        _build_command(base_cmd, "setup"),
        _build_command(base_cmd, "geogrid"),
    ]

    # real.exe runs once per cycle, or once for the whole experiment in restart mode
    real_runs: list[dict[str, int]]
    if exp.cfg.assimilation.cycling_mode == "restart":
        real_runs = [{}]
    else:
        real_runs = [{"cycle": cycle} for cycle in range(len(exp.cycles))]

    if exp.cfg.data.per_member_meteorology:
        commands.append(f"for MEMBER in {{0..{len(exp.members) - 1}}}; do")
        commands.append(_build_command(base_cmd, "ungrib", member="$MEMBER"))
        commands.append(_build_command(base_cmd, "metgrid"))
        commands.extend(
            [
                _build_command(base_cmd, "real", member="$MEMBER", **real_args)
                for real_args in real_runs
            ]
        )
        commands.append("done")
        # Interpolates the chemistry for all members at once, in parallel
        commands.append(_build_command(base_cmd, "interpolate-chem"))
    else:
        commands.extend(
            [
                _build_command(base_cmd, "ungrib"),
                _build_command(base_cmd, "metgrid"),
            ]
            + [_build_command(base_cmd, "real", **real_args) for real_args in real_runs]
            + [
                _build_command(base_cmd, "interpolate-chem"),
            ]
        )

    jobfile = exp.paths.jobfiles / "preprocess.sh"
    jobfile.parent.mkdir(parents=True, exist_ok=True)

    dynamic_directives = {
        "job-name": f"{exp.cfg.metadata.name}_preprocess",
        "output": f"{exp.paths.logs_slurm.resolve()}/%j-preprocess.out",
    }

    jobfile.write_text(
        templates.generate(
            "slurm_job.sh.j2",
            slurm_directives=exp.cfg.slurm.directives.default
            | exp.cfg.slurm.directives.preprocess
            | dynamic_directives,
            env_modules=exp.cfg.slurm.env_modules,
            commands=commands,
            pre_commands=exp.cfg.slurm.pre_commands,
        )
    )
    logger.info(f"Wrote jobfile to {jobfile}")

    return jobfile


def generate_advance_jobfiles(exp: experiment.Experiment) -> list[Path]:
    """
    Generates individual SLURM jobfiles to advance each non-advanced member.

    .. deprecated::
        Use :func:`generate_advance_array_jobfile` instead, which generates a single
        SLURM job array file.

    Returns:
        A list of Path objects to the jobfiles
    """

    exp.paths.jobfiles.mkdir(parents=True, exist_ok=True)

    # Write one jobfile for each member
    base_cmd = f"{exp.cfg.slurm.command_prefix} wrf-ensembly {exp.paths.experiment_path.resolve()} ensemble advance-member"

    files = []
    for member in exp.members:
        if member.advanced:
            logger.info(f"Member {member.i} already advanced. Skipping...")
            continue

        i = member.i
        jobfile = exp.paths.jobfiles / f"advance_member_{i}.job.sh"

        dynamic_directives = {
            "job-name": f"{exp.cfg.metadata.name}_advance_member_{i}",
            "output": f"{exp.paths.logs_slurm.resolve()}/%j-advance_member_{i}.out",
        }

        jobfile.write_text(
            templates.generate(
                "slurm_job.sh.j2",
                slurm_directives=exp.cfg.slurm.directives.default
                | exp.cfg.slurm.directives.advance_model
                | dynamic_directives,
                env_modules=exp.cfg.slurm.env_modules,
                commands=[_build_command(base_cmd, "", member=i)],
                pre_commands=exp.cfg.slurm.pre_commands,
            )
        )

        logger.info(f"Jobfile for member {i} written to {jobfile}")
        files.append(jobfile)
    return files


def generate_advance_array_jobfile(
    exp: experiment.Experiment,
    max_parallel: int | None = None,
) -> tuple[Path, list[int]] | None:
    """
    Generates a single SLURM job array jobfile to advance all non-advanced members.
    Each array task advances one member, using $SLURM_ARRAY_TASK_ID as the member index.

    Args:
        exp: The experiment
        max_parallel: Maximum number of array tasks running simultaneously. If None, no limit.

    Returns:
        A tuple of (Path to jobfile, list of pending member indices), or None if all
        members are already advanced.
    """

    pending = [m.i for m in exp.members if not m.advanced]
    if not pending:
        logger.info("All members already advanced, no jobfile generated")
        return None

    exp.paths.jobfiles.mkdir(parents=True, exist_ok=True)

    array_spec = ",".join(str(i) for i in pending)
    if max_parallel is not None:
        array_spec += f"%{max_parallel}"

    jobfile = exp.paths.jobfiles / "advance_members_array.job.sh"
    dynamic_directives = {
        "job-name": f"{exp.cfg.metadata.name}_advance_members",
        "output": f"{exp.paths.logs_slurm.resolve()}/%A_%a-advance_member.out",
        "array": array_spec,
    }

    # With segments, the time limit follows the segment's length
    segment = exp.segment_of(exp.current_cycle_i)
    if segment is not None and segment.first == exp.current_cycle_i:
        limit = min(
            segment.estimated_walltime_s * exp.cfg.segments.safety_factor,
            utils.parse_slurm_time(exp.cfg.segments.max_walltime),
        )
        dynamic_directives["time"] = utils.format_slurm_time(max(limit, 60))
        logger.info(
            f"Time limit {dynamic_directives['time']} for segment {segment} "
            f"(rate from {segment.rate_source})"
        )

    base_cmd = f"{exp.cfg.slurm.command_prefix} wrf-ensembly {exp.paths.experiment_path.resolve()} ensemble advance-member"
    commands = [
        "sleep 2",
        "sleep $((SLURM_ARRAY_TASK_ID % 10))",
        _build_command(base_cmd, "", member="$SLURM_ARRAY_TASK_ID"),
    ]

    jobfile.write_text(
        templates.generate(
            "slurm_job.sh.j2",
            slurm_directives=exp.cfg.slurm.directives.default
            | exp.cfg.slurm.directives.advance_model
            | dynamic_directives,
            env_modules=exp.cfg.slurm.env_modules,
            commands=commands,
            pre_commands=exp.cfg.slurm.pre_commands,
        )
    )
    logger.info(f"Wrote array jobfile to {jobfile} for members {array_spec}")

    return jobfile, pending


def generate_make_analysis_jobfile(
    exp: experiment.Experiment,
    cycle: int | None = None,
    queue_next_cycle: bool = False,
    compute_postprocess: bool = False,
    clean_scratch: bool = False,
    run_until: int | None = None,
):
    """
    Generates a jobfile for the `filter`, `analysis` and `cycle` steps. At runtime, the
    script will check whether observations exist for the current cycle. If they do, all
    steps (filter, analysis, cycle) are run. If they don't, only the cycle step is run
    with the `--use-forecast` flag. With segments, `finish-segment` runs first.

    Args:
        exp: The experiment
        cycle: The cycle for which to run the analysis command; with segments, the last
            cycle of the segment.
        queue_next_cycle: Whether to queue the next cycle after the current one is done.
        compute_postprocess: Whether to compute postprocess after the analysis step.
        delete_members: Whether to delete the members' forecasts after processing them.
        run_until: --run-until argument to pass to `run-experiment`

    Returns:
        A Path object to the jobfile
    """

    exp.paths.jobfiles.mkdir(parents=True, exist_ok=True)

    obs_file = exp.paths.obs / f"cycle_{cycle:03}.obs_seq"
    obs_file = obs_file.resolve()
    if not obs_file.exists():
        logger.warning(
            f"Observation file {obs_file} does not exist! Filter won't run if it is not created for cycle {cycle}"
        )

    # `apply-perturbations` runs after `cycle`, so it perturbs the next cycle
    next_cycle = cycle + 1
    pert_file = exp.paths.data_diag / "perturbations" / f"perts_cycle_{next_cycle}.nc"
    pert_file = pert_file.resolve()
    if (
        next_cycle < len(exp.cycles)
        and perturbations.applied_at_cycle(exp.cfg, next_cycle)
        and not pert_file.exists()
    ):
        logger.warning(
            f"Perturbation file {pert_file} does not exist! Apply perturbations won't run if it is not created for cycle {next_cycle}"
        )

    jobfile = exp.paths.jobfiles / f"cycle_{cycle}_make_analysis.job.sh"

    dynamic_directives = {
        "job-name": f"{exp.cfg.metadata.name}_analysis_cycle_{cycle}",
        "output": f"{exp.paths.logs_slurm.resolve()}/%j-analysis_cycle_{cycle}.out",
    }

    base_cmd = f"{exp.cfg.slurm.command_prefix} wrf-ensembly {exp.paths.experiment_path} ensemble {{subcommand}}"
    # With segments, `cycle` plans the next one, which ends at --run-until at the latest
    cycle_args = {"run_until": run_until} if run_until is not None else {}
    commands = [
        # Moves the experiment from the first to the last cycle of a segment
        *(
            [_build_command(base_cmd, "finish-segment")]
            if exp.cfg.segments.enabled
            else []
        ),
        f"if [ -f {obs_file} ]; then",
        _build_command(base_cmd, "filter"),
        _build_command(base_cmd, "analysis"),
        "fi",
    ]
    # The final analysis completes the experiment: no nonexistent next cycle,
    # perturbation, boundary update or dependent job should be attempted.
    if next_cycle < len(exp.cycles):
        commands.extend(
            [
                _build_command(base_cmd, "cycle", **cycle_args),
                f"if [ -f {pert_file} ]; then",
                _build_command(base_cmd, "apply-perturbations"),
                "fi",
                _build_command(base_cmd, "update-bc"),
            ]
        )

    if (
        queue_next_cycle
        and not exp.cfg.diagnostics.enabled
        and next_cycle < len(exp.cycles)
    ):
        args = ""
        if compute_postprocess:
            args += " --run-postprocess"
            if clean_scratch:
                args += " --clean-scratch"
        if run_until is not None:
            args += f" --run-until {run_until}"

        commands.append(
            f"{exp.cfg.slurm.command_prefix} wrf-ensembly {exp.paths.experiment_path} slurm run-experiment {args}"
        )

    jobfile.write_text(
        templates.generate(
            "slurm_job.sh.j2",
            slurm_directives=exp.cfg.slurm.directives.default
            | exp.cfg.slurm.directives.make_analysis
            | dynamic_directives,
            env_modules=exp.cfg.slurm.env_modules,
            commands=commands,
            pre_commands=exp.cfg.slurm.pre_commands,
        )
    )
    logger.info(f"Wrote jobfile to {jobfile}")

    return jobfile


def generate_postprocess_jobfile(
    exp: experiment.Experiment,
    cycle: int,
    clean: bool = False,
    *,
    queue_next_cycle: bool = False,
    run_until: int | None = None,
) -> Path:
    """
    Generates a jobfile to run the `postprocessing` steps.

    Args:
        exp: The experiment
        cycle: The cycle for which to run the postprocess commands.
        clean: Whether to clean the scratch directory after postprocessing.

    Returns:
        A Path object to the jobfile
    """

    exp.paths.jobfiles.mkdir(parents=True, exist_ok=True)

    jobfile = exp.paths.jobfiles / f"cycle_{cycle}_postprocess.job.sh"
    dynamic_directives = {
        "job-name": f"{exp.cfg.metadata.name}_postprocess_cycle_{cycle}",
        "output": f"{exp.paths.logs_slurm.resolve()}/%j-postprocess.out",
    }

    base_cmd = f"{exp.cfg.slurm.command_prefix} wrf-ensembly {exp.paths.experiment_path.resolve()} postprocess {{subcommand}}"
    commands = [
        _build_command(
            base_cmd,
            "run",
            cycle=cycle,
        ),
    ]

    # The cycle must be given: by the time this job runs, the experiment has usually
    # moved on, and `clean` defaults to the current cycle
    if clean:
        commands.append(_build_command(base_cmd, "clean", cycle=cycle))
    if (
        queue_next_cycle
        and cycle + 1 < len(exp.cycles)
        and (run_until is None or cycle < run_until)
    ):
        args = " --run-postprocess"
        if run_until is not None:
            args += f" --run-until {run_until}"
        if clean:
            args += " --clean-scratch"
        commands.append(
            f"{exp.cfg.slurm.command_prefix} wrf-ensembly {exp.paths.experiment_path} slurm run-experiment{args}"
        )

    jobfile.write_text(
        templates.generate(
            "slurm_job.sh.j2",
            slurm_directives=exp.cfg.slurm.directives.default
            | exp.cfg.slurm.directives.postprocess
            | dynamic_directives,
            env_modules=exp.cfg.slurm.env_modules,
            commands=commands,
            pre_commands=exp.cfg.slurm.pre_commands,
        )
    )
    logger.info(f"Wrote jobfile to {jobfile}")

    return jobfile


def generate_postprocess_array_jobfile(
    exp: experiment.Experiment,
    first_cycle: int,
    last_cycle: int,
    max_parallel: int,
    clean: bool = False,
) -> Path:
    """
    Generates a SLURM job array jobfile to run postprocessing for a range of cycles.
    Each array task processes one cycle, using $SLURM_ARRAY_TASK_ID as the cycle index.

    Args:
        exp: The experiment
        first_cycle: First cycle index (inclusive)
        last_cycle: Last cycle index (inclusive)
        max_parallel: Maximum number of array tasks running simultaneously
        clean: Whether to clean the scratch directory after postprocessing.

    Returns:
        A Path object to the jobfile
    """

    exp.paths.jobfiles.mkdir(parents=True, exist_ok=True)

    jobfile = (
        exp.paths.jobfiles / f"postprocess_array_{first_cycle}_{last_cycle}.job.sh"
    )
    dynamic_directives = {
        "job-name": f"{exp.cfg.metadata.name}_postprocess",
        "output": f"{exp.paths.logs_slurm.resolve()}/%A_%a-postprocess.out",
        "array": f"{first_cycle}-{last_cycle}%{max_parallel}",
    }

    base_cmd = f"{exp.cfg.slurm.command_prefix} wrf-ensembly {exp.paths.experiment_path.resolve()} postprocess {{subcommand}}"
    commands = [
        _build_command(base_cmd, "run", cycle="$SLURM_ARRAY_TASK_ID"),
    ]

    if clean:
        commands.append(_build_command(base_cmd, "clean", cycle="$SLURM_ARRAY_TASK_ID"))

    jobfile.write_text(
        templates.generate(
            "slurm_job.sh.j2",
            slurm_directives=exp.cfg.slurm.directives.default
            | exp.cfg.slurm.directives.postprocess
            | dynamic_directives,
            env_modules=exp.cfg.slurm.env_modules,
            commands=commands,
            pre_commands=exp.cfg.slurm.pre_commands,
        )
    )
    logger.info(f"Wrote array jobfile to {jobfile}")

    return jobfile
