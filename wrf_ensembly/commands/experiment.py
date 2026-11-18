import csv
import shutil
import sys
from importlib import resources
from pathlib import Path

import click
from rich.console import Console
from rich.table import Column, Table

from wrf_ensembly import config, cycling, experiment, utils
from wrf_ensembly.click_utils import GroupWithStartEndPrint, pass_experiment_path
from wrf_ensembly.console import logger


@click.group(name="experiment", cls=GroupWithStartEndPrint)
def experiment_cli():
    pass


@experiment_cli.command()
@click.argument("template", required=True)
@pass_experiment_path
def create(experiment_path: Path, template: str):
    """
    Create a new experiment directory at EXPERIMENT_PATH. The TEMPLATE argument specifies
    which config file template to use when creating the experiment. Available templates are
    located in `wrf_ensembly/config_templates/`. The template name should not include the `.toml`
    extension, e.g., `default` for `default.toml`.

    If in doubt, use the `iridium_chem_4.6.0` template and modify it to your needs.
    """

    logger.setup("experiment-create", experiment_path)

    # Create directory tree, add config file
    root = experiment_path
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as ex:
        logger.error(f"Could not create directory `{root}`: {ex}")
        sys.exit(1)

    with resources.path(
        "wrf_ensembly.config_templates", f"{template}.toml"
    ) as config_template_path:
        if config_template_path is None or not config_template_path.exists():
            available_files = [f.stem for f in config_template_path.parent.iterdir()]
            available_files = ", ".join(available_files)

            logger.error(f"Template `{template}` not found.")
            logger.error(f"Available templates: {available_files}")
            sys.exit(1)

        utils.copy(config_template_path, root / "config.toml")

    exp = experiment.Experiment(experiment_path)
    exp.paths.create_directories()
    exp.state.initialize()

    logger.info("Experiment created successfully!")


@experiment_cli.command()
@click.option(
    "--force",
    is_flag=True,
    help="If model directory already exists, remove and copy again",
)
@pass_experiment_path
def copy_model(experiment_path: Path, force: bool):
    """
    Setup the experiment by doing the following
    """

    logger.setup("experiment-copy-model", experiment_path)
    exp = experiment.Experiment(experiment_path)

    # Check if WRF/WPS directories already exist
    if exp.paths.work_wrf.exists():
        if force:
            logger.info(f"Removing existing WRF directory {exp.paths.work_wrf}")
            shutil.rmtree(exp.paths.work_wrf)
        else:
            logger.error(f"WRF directory {exp.paths.work_wrf} already exists")
            sys.exit(1)
    if exp.paths.work_wps.exists():
        if force:
            logger.info(f"Removing existing WPS directory {exp.paths.work_wps}")
            shutil.rmtree(exp.paths.work_wps)
        else:
            logger.error(f"WPS directory {exp.paths.work_wps} already exists")
            sys.exit(1)

    # Copy WRF/WPS in the work directory
    # Depending on whether WRF was built using the traditional buildscripts or CMake, the binaries will be either in
    # `run/` with the exe suffix (old scripts) or inside `install/bin` without the suffix. CMake also installs the
    # data files in `install/run`. When both builds exist, the CMake one wins: a classic build left over in `run/`
    # is usually stale and would otherwise shadow it.
    wrf_required_binaries = ["wrf", "real", "tc", "ndown"]
    wrf_root = exp.cfg.directories.wrf_root
    cmake_install = next(
        (
            candidate
            for candidate in (wrf_root / "install", wrf_root)
            if (candidate / "bin" / "wrf").is_file()
        ),
        None,
    )
    installed_prefix = cmake_install is not None
    if installed_prefix:
        logger.info(f"Using installed WRF in {cmake_install}")
        run_dir = cmake_install / "run"
        binary_sources = {b: cmake_install / "bin" / b for b in wrf_required_binaries}
    else:
        logger.info(f"Using the classic build of WRF in {wrf_root / 'run'}")
        run_dir = wrf_root / "run"
        binary_sources = {b: run_dir / f"{b}.exe" for b in wrf_required_binaries}
    for required in ("wrf", "real"):
        if not binary_sources[required].is_file():
            raise FileNotFoundError(
                f"Missing required WRF executable: {binary_sources[required]}"
            )

    def link_file(source, destination):
        Path(destination).symlink_to(Path(source).resolve())
        return str(destination)

    # Binaries are copied separately below, skip them (and the CMake symlinks to them) here
    binary_names = {
        *wrf_required_binaries,
        *(f"{b}.exe" for b in wrf_required_binaries),
    }
    shutil.copytree(
        run_dir,
        exp.paths.work_wrf,
        symlinks=False,
        copy_function=link_file if installed_prefix else shutil.copy2,
        ignore=lambda d, names: (
            [n for n in names if n in binary_names] if Path(d) == run_dir else []
        ),
    )

    for binary_name, source in binary_sources.items():
        if source.exists():
            if installed_prefix:
                link_file(source, exp.paths.work_wrf / f"{binary_name}.exe")
            else:
                utils.copy(source, exp.paths.work_wrf / f"{binary_name}.exe")
            logger.info(f"- {binary_name}: {source}")
        else:
            logger.warning(f"- {binary_name}: not found at {source}")

    logger.info(f"Copied WRF to {exp.paths.work_wrf}")

    # For WPS the situation is similar, the binaries are either places at the root directory
    # or at `install/bin`. In this case we only need the binaries, geogrid's tables and
    # ungrib variable tables.
    exp.paths.work_wps.mkdir(parents=True, exist_ok=True)
    tables_root = exp.cfg.directories.wps_tables or exp.cfg.directories.wps_root
    geogrid_source = tables_root / "geogrid"
    if not (geogrid_source / "GEOGRID.TBL.ARW").is_file():
        raise FileNotFoundError(
            f"Missing WPS tables in {tables_root}; set directories.wps_tables"
        )
    geogrid_target = exp.paths.work_wps / "geogrid"
    geogrid_target.mkdir(exist_ok=True)
    for table in geogrid_source.glob("*TBL*"):
        utils.copy(table, geogrid_target / table.name)

    ungrib_vtable_source = tables_root / "ungrib" / "Variable_Tables"
    ungrib_vtable_target = exp.paths.work_wps / "ungrib" / "Variable_Tables"
    shutil.copytree(ungrib_vtable_source, ungrib_vtable_target)

    metgrid_table_source = tables_root / "metgrid" / "METGRID.TBL.ARW"
    metgrid_table_target = exp.paths.work_wps / "metgrid" / "METGRID.TBL.ARW"
    metgrid_table_target.parent.mkdir(exist_ok=True)
    utils.copy(metgrid_table_source, metgrid_table_target)
    # metgrid.exe opens METGRID.TBL, which WPS links to the ARW table
    (metgrid_table_target.parent / "METGRID.TBL").symlink_to(metgrid_table_target.name)

    wps_required_binaries = ["geogrid", "ungrib", "metgrid"]
    for binary_name in wps_required_binaries:
        target_path = exp.paths.work_wps / f"{binary_name}.exe"
        classic_source_path = exp.cfg.directories.wps_root / f"{binary_name}.exe"
        cmake_source_path = (
            exp.cfg.directories.wps_root / "install" / "bin" / binary_name
        )
        # Accept a CMake install prefix directly as well as source/install.
        sources = [
            cmake_source_path,
            exp.cfg.directories.wps_root / "bin" / binary_name,
            classic_source_path,
        ]
        source = next((p for p in sources if p.is_file()), None)
        if source is None:
            raise FileNotFoundError(
                f"WPS binary {binary_name} not found in {exp.cfg.directories.wps_root}"
            )
        link_file(source, target_path)

    logger.info(f"Copied WPS to {exp.paths.work_wps}")

    for j in range(exp.cfg.assimilation.n_members):
        member_dir = exp.paths.member_path(j)

        if member_dir.exists():
            if force:
                logger.info(f"Removing existing member directory {member_dir}")
                shutil.rmtree(member_dir)
            else:
                logger.error(f"Member directory {member_dir} already exists")
                sys.exit(1)

        shutil.copytree(
            exp.paths.work_wrf, member_dir, dirs_exist_ok=True, symlinks=True
        )
        logger.info(f"Copied WRF to {member_dir}")


@experiment_cli.command()
@click.option(
    "--to-csv", type=click.Path(path_type=Path), help="Write cycle info to CSV file"
)
@pass_experiment_path
def cycle_info(experiment_path: Path, to_csv: Path | None):
    """Prints cycle information"""

    logger.setup("experiment-cycle-info", experiment_path)
    cfg = config.read_config(experiment_path / "config.toml")

    cycles = cycling.get_cycle_information(cfg)

    table = Table(
        "i",
        "Start",
        "End",
        Column(header="Duration", justify="right"),
        title="Cycle information",
    )

    for c in cycles:
        table.add_row(
            str(c.index),
            c.start.strftime("%Y-%m-%d %H:%M"),
            c.end.strftime("%Y-%m-%d %H:%M"),
            utils.seconds_to_pretty_hours((c.end - c.start).total_seconds()),
        )

    Console().print(table)

    if to_csv is not None:
        with open(to_csv, "w", newline="") as fout:
            writer = csv.writer(fout)
            writer.writerow(["cycle_i", "start", "end", "duration_h"])
            for c in cycles:
                writer.writerow(
                    [
                        c.index,
                        c.start.strftime("%Y-%m-%d %H:%M"),
                        c.end.strftime("%Y-%m-%d %H:%M"),
                        int((c.end - c.start).total_seconds() // 60 // 60),
                    ]
                )


@experiment_cli.command()
@pass_experiment_path
def setup_dart(experiment_path: Path):
    """
    Setup DART by writing the namelist and copying any files specified in the config
    """

    logger.setup("experiment-setup-dart", experiment_path)
    exp = experiment.Experiment(experiment_path)

    exp.setup_dart()
