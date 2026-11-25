"""Prior-dependent WV errors; original observations remain the source on every run."""

from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from netCDF4 import Dataset, chartostring

from wrf_ensembly.fortran_namelists import write_namelist
from wrf_ensembly.stage_timing import stage
from wrf_ensembly.observations.seviri_height import (
    member_pressures,
    highest_member_pressure,
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_patched_identity(original, checked, edited):
    """Allow only angular round-off from DART's degree/radian round-trip.

    Values, times, metadata, QC and row order remain exact. Only longitude and
    latitude receive an absolute 1e-12 degree tolerance, with no relative term.
    The intended variance/pressure edits are validated separately by the caller.
    """
    coordinates = ["longitude", "latitude"]
    if not original.drop(columns=[*edited, *coordinates]).equals(
        checked.drop(columns=[*edited, *coordinates])
    ):
        raise ValueError("Observation editor changed protected observation contents")
    for coordinate in coordinates:
        before, after = original[coordinate].to_numpy(), checked[coordinate].to_numpy()
        if not (
            np.isfinite(before).all()
            and np.isfinite(after).all()
            and np.allclose(before, after, atol=1e-12, rtol=0)
        ):
            raise ValueError(
                f"Observation editor changed {coordinate} beyond round-off"
            )


def cloud_errors(observed, clear, cloudy, channels, cfg, base_variance):
    """Eq. 2 predictor: absolute values FIRST, then average over members.

    The bounded linear standard-deviation response is our approximation, not
    the paper's empirically fitted polynomial. Existing error multipliers are
    retained relative to the explicitly configured preparation sigma.
    """
    observed = np.asarray(observed, dtype=float)
    clear, cloudy = np.asarray(clear), np.asarray(cloudy)
    if (
        clear.shape != cloudy.shape
        or clear.ndim != 2
        or clear.shape[1] != len(observed)
    ):
        raise ValueError("Forward operators must have shape (members, observations)")
    if not all(np.isfinite(x).all() for x in (observed, clear, cloudy, base_variance)):
        raise ValueError("Non-finite input to cloud error calculation")
    if (np.asarray(base_variance) <= 0).any():
        raise ValueError("Base error variances must be positive")
    impact = ((np.abs(cloudy - clear) + np.abs(observed[None, :] - clear)) / 2).mean(
        axis=0
    )
    sigma = np.empty(len(observed))
    for channel in (5, 6):
        selected = np.asarray(channels) == channel
        bounds = cfg.channels[str(channel)]
        if bounds.error_curve is None:
            sigma[selected] = bounds.minimum + (
                bounds.maximum - bounds.minimum
            ) * np.minimum(impact[selected] / bounds.saturation, 1.0)
        else:
            knots = np.asarray(bounds.error_curve)
            sigma[selected] = np.interp(impact[selected], knots[:, 0], knots[:, 1])
    if not np.isin(channels, [5, 6]).all():
        raise ValueError("Only SEVIRI WV channels 5 and 6 supported")
    sigma *= np.sqrt(base_variance) / cfg.preparation_sigma
    return impact, sigma**2


SINGLE_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "OMP_DYNAMIC": "FALSE",
    "OMP_MAX_ACTIVE_LEVELS": "1",
}


def diagnostic_worker_count(requested, members):
    """Respect the parent process affinity and the node-local Slurm budget."""
    try:
        available = len(os.sched_getaffinity(0))
    except AttributeError:
        available = os.cpu_count() or 1
    if "SLURM_NTASKS" in os.environ:
        slots = int(os.environ["SLURM_NTASKS"]) * int(
            os.environ.get("SLURM_CPUS_PER_TASK", "1")
        )
        nodes = int(os.environ.get("SLURM_JOB_NUM_NODES", "1"))
        available = min(available, max(1, slots // nodes))
    return max(1, min(requested, members, available))


def _run(command, cwd):
    result = subprocess.run(
        [str(x) for x in command],
        cwd=cwd,
        capture_output=True,
        text=True,
        env={**os.environ, **SINGLE_THREAD_ENV},
    )
    if result.returncode:
        raise RuntimeError(
            f"SEVIRI error diagnostic failed in {cwd}: {command}\n{result.stdout[-4000:]}\n{result.stderr[-2000:]}"
        )


def _inspect(helper, sequence, cwd, name):
    output = cwd / f"{name}.csv"
    _run([helper, "inspect", sequence, output], cwd)
    return pd.read_csv(output)


def update_errors(exp, cycle_index: int):
    """Recompute from immutable base and current priors; publish atomically.

    A failed member/forward operator aborts the caller, including the filter
    hook. No previously adjusted sequence is accepted as the base.
    """
    started = time.perf_counter()
    cfg = exp.cfg.observations.seviri_errors
    assign_pressure = cfg.flow_dependent_pressure
    if not cfg.enabled:
        raise ValueError("Enable observations.seviri_errors before updating errors")
    binary_dir = exp.cfg.directories.dart_bin
    if binary_dir is None:
        raise ValueError("SEVIRI errors require directories.dart_bin")
    helper = (binary_dir / "seviri_obs_errors").resolve()
    pmo = (binary_dir / "perfect_model_obs").resolve()
    for executable in (helper, pmo):
        if not executable.is_file():
            raise FileNotFoundError(executable)
    stem = f"cycle_{cycle_index:03d}"
    base = (exp.paths.obs / f"{stem}.base.obs_seq").resolve()
    if not base.exists():
        raise FileNotFoundError(
            f"Missing original {base}; run observations prepare-cycles"
        )
    cycle = exp.cycles[cycle_index]
    priors = [
        (
            exp.paths.scratch_forecasts_path(cycle_index, member)
            / f"wrfout_d01_{cycle.end:%Y-%m-%d_%H:%M:%S}"
        ).resolve()
        for member in range(exp.cfg.assimilation.n_members)
    ]
    prior_hashes = []
    for prior in priors:
        with Dataset(prior) as ds:
            if int(getattr(ds, "USE_THETA_M", 1)) != 0:
                raise ValueError(
                    f"{prior}: DART requires dry theta (USE_THETA_M=0); regenerate ICs"
                )
            timestamp = str(chartostring(ds.variables["Times"][:])[0])
            if timestamp != cycle.end.strftime("%Y-%m-%d_%H:%M:%S"):
                raise ValueError(f"Wrong prior time in {prior}: {timestamp}")
        prior_hashes.append(sha256(prior))
    base_hash = sha256(base)
    nml = deepcopy(exp.cfg.dart_namelist)
    for group in ("model_nml", "obs_def_rttov_nml", "perfect_model_obs_nml"):
        if group not in nml:
            raise ValueError(f"Missing complete dart_namelist.{group}")
    if assign_pressure and (
        not nml["obs_def_rttov_nml"].get("add_clouds", True)
        or nml["obs_def_rttov_nml"].get("add_aerosl", False)
    ):
        raise ValueError("Transmission heights require clouds on and aerosols off")
    extras = {}
    for item in exp.cfg.extra_dart_files:
        source = Path(item.source).resolve()
        name = item.destination_name or source.name
        if Path(name).name != name or name in {
            "input.nml",
            "wrfinput_d01",
            "obs_seq.in",
            "obs_seq.out",
        }:
            raise ValueError(f"Invalid diagnostic runtime filename: {name}")
        extras[name] = source
    provenance = {
        "base_sha256": base_hash,
        "implementation_sha256": sha256(Path(__file__)),
        "priors": [{"path": str(p), "sha256": h} for p, h in zip(priors, prior_hashes)],
        "executables": {str(p): sha256(p) for p in (helper, pmo)},
        "extra_files": {str(p): sha256(p) for p in extras.values()},
        "parameters": {
            "preparation_sigma": cfg.preparation_sigma,
            "channels": {k: vars(v) for k, v in cfg.channels.items()},
        },
        "dart_namelist": nml,
        "predictor": "mean_members((abs(all-clear)+abs(observed-clear))/2)",
        "response": "bounded linear sigma; existing preparation multipliers retained",
        "height_assignment": (
            "min_members(p at first downward gas*cloud extinction transmission=0.5 crossing); "
            "linear transmission interpolation in ln(p); no fallback"
            if assign_pressure
            else "disabled; original observation pressures retained"
        ),
    }
    # Same filesystem as output for atomic replacement, removed even on failure.
    with TemporaryDirectory(prefix=f".{stem}-errors-", dir=exp.paths.obs) as temporary:
        work = Path(temporary).resolve()
        # Helper needs only a small independent namelist and sensor definitions.
        inspect_dir = work / "inspect"
        inspect_dir.mkdir()
        write_namelist(
            {
                "utilities_nml": {},
                "obs_sequence_nml": {},
                "obs_kind_nml": {},
                "location_nml": {},
                "obs_def_rttov_nml": nml["obs_def_rttov_nml"],
            },
            inspect_dir / "input.nml",
        )
        for name, source in extras.items():
            (inspect_dir / name).symlink_to(source)
        original = _inspect(helper, base, inspect_dir, "original")
        if (original.qc != 0).any():
            raise ValueError("Base contains nonzero QC; prepare good observations only")
        if assign_pressure:
            if not {"metadata_key", "which_vert"}.issubset(original.columns):
                raise ValueError(
                    "Height assignment requires the updated DART inspection helper"
                )
            if not original.which_vert.eq(2).all():
                raise ValueError(
                    "Height assignment requires pressure-coordinate base observations"
                )
        identity = [
            "index",
            "kind",
            "sat_id",
            "channel",
            "longitude",
            "latitude",
            "vertical",
            "day",
            "second",
            "sat_az",
            "sat_ze",
        ]
        workers = diagnostic_worker_count(cfg.diagnostic_workers, len(priors))

        def diagnose_member(item):
            member, prior = item
            member_started = time.perf_counter()
            predictions = {}
            pressure = None
            for cloudy in (False, True):
                run = work / f"member_{member:03d}_{'all' if cloudy else 'clear'}"
                run.mkdir()
                for name, source in extras.items():
                    (run / name).symlink_to(source)
                (run / "wrfinput_d01").symlink_to(prior)
                shutil.copyfile(base, run / "obs_seq.in")
                local = deepcopy(nml)
                local["perfect_model_obs_nml"].update(
                    read_input_state_from_file=True,
                    input_state_files=["wrfinput_d01"],
                    single_file_in=False,
                    write_output_state_to_file=False,
                    obs_seq_in_file_name="obs_seq.in",
                    obs_seq_out_file_name="obs_seq.out",
                    init_time_days=-1,
                    init_time_seconds=-1,
                    async_=0,
                    first_obs_days=-1,
                    first_obs_seconds=-1,
                    last_obs_days=-1,
                    last_obs_seconds=-1,
                )
                # async is a Python keyword, but a literal DART namelist key.
                local["perfect_model_obs_nml"].pop("async_", None)
                local["perfect_model_obs_nml"]["async"] = 0
                local["obs_def_rttov_nml"]["add_clouds"] = cloudy
                if assign_pressure:
                    local["obs_def_rttov_nml"]["seviri_transmission_file"] = (
                        "seviri_transmission.csv" if cloudy else ""
                    )
                write_namelist(local, run / "input.nml")
                with stage(
                    exp,
                    "rttov_all_sky" if cloudy else "rttov_clear",
                    cycle_index,
                    member=member,
                    kind="substage",
                ):
                    _run([pmo], run)
                result = _inspect(helper, run / "obs_seq.out", run, "truth")
                if not original[identity].equals(result[identity]):
                    raise ValueError(
                        "Forward operator changed observation identity/order"
                    )
                if (
                    (result.qc != 0).any()
                    or not np.isfinite(result.truth).all()
                    or (result.truth <= 0).any()
                ):
                    raise ValueError(
                        f"Invalid RTTOV truth/QC for member {member}, cloudy={cloudy}"
                    )
                predictions[cloudy] = result.truth.to_numpy()
                if assign_pressure and cloudy:
                    path = run / "seviri_transmission.csv"
                    if not path.is_file():
                        raise RuntimeError(
                            "RTTOV did not export transmission diagnostics; rebuild DART"
                        )
                    pressure = member_pressures(pd.read_csv(path), original)
                    # Keep compact per-member heights, not all raw level profiles.
                    path.unlink()
            return predictions, pressure, time.perf_counter() - member_started

        # Threads orchestrate independent external programs; no worker reads
        # netCDF through Python. All prior validation above is serial because
        # common netCDF/HDF5 builds are not thread-safe. Ordered map keeps the
        # ensemble member axis deterministic, regardless of completion order.
        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(diagnose_member, enumerate(priors)))
        predictions = {
            cloudy: [result[0][cloudy] for result in results]
            for cloudy in (False, True)
        }
        height_pressures = [result[1] for result in results] if assign_pressure else []
        provenance["diagnostic_execution"] = {
            "requested_workers": cfg.diagnostic_workers,
            "effective_workers": workers,
            "thread_limits": SINGLE_THREAD_ENV,
            "member_elapsed_seconds": [result[2] for result in results],
            "calls_per_member": 2,
        }
        with stage(exp, "error_height_calculation", cycle_index):
            impact, variance = cloud_errors(
                original.observed.to_numpy(),
                predictions[False],
                predictions[True],
                original.channel.to_numpy(),
                cfg,
                original.variance.to_numpy(),
            )
            rows = work / "variances.txt"
            pressure = (
                highest_member_pressure(height_pressures) if assign_pressure else None
            )
            if assign_pressure:
                rows.write_text(
                    "".join(
                        f"{i + 1} {v:.17g} {p:.17g}\n"
                        for i, (v, p) in enumerate(zip(variance, pressure))
                    )
                )
            else:
                rows.write_text(
                    "".join(f"{i + 1} {v:.17g}\n" for i, v in enumerate(variance))
                )
        staged = work / "updated.obs_seq"
        with stage(exp, "error_height_patch_validation", cycle_index):
            _run(
                [
                    helper,
                    "patch-height" if assign_pressure else "patch",
                    base,
                    staged,
                    rows,
                ],
                inspect_dir,
            )
            checked = _inspect(helper, staged, inspect_dir, "checked")
            edited = ["variance", "vertical"] if assign_pressure else ["variance"]
            validate_patched_identity(original, checked, edited)
            if not np.allclose(checked.variance, variance, rtol=1e-12, atol=0):
                raise ValueError(
                    "Variance editor did not preserve calculated variances"
                )
            if assign_pressure and not np.allclose(
                checked.vertical, pressure, rtol=1e-12, atol=0
            ):
                raise ValueError(
                    "Observation editor did not preserve localization pressures"
                )
            if sha256(base) != base_hash or any(
                sha256(p) != h for p, h in zip(priors, prior_hashes)
            ):
                raise RuntimeError(
                    "Original observations or priors changed during diagnostics"
                )
        diagnostic = original.copy()
        diagnostic["cloud_impact_K"] = impact
        diagnostic["updated_variance_K2"] = variance
        if assign_pressure:
            diagnostic["updated_pressure_Pa"] = pressure
            for member, values in enumerate(height_pressures):
                diagnostic[f"pressure_member_{member:03d}_Pa"] = values
        for cloudy, arrays in predictions.items():
            for member, values in enumerate(arrays):
                diagnostic[f"{'all' if cloudy else 'clear'}_member_{member:03d}_K"] = (
                    values
                )
        diagnostic.to_csv(work / "diagnostics.csv", index=False)
        provenance["output_sha256"] = sha256(staged)
        provenance["elapsed_seconds"] = time.perf_counter() - started
        (work / "manifest.json").write_text(
            json.dumps(provenance, indent=2, default=str) + "\n"
        )
        os.replace(work / "diagnostics.csv", exp.paths.obs / f"{stem}.errors.csv")
        os.replace(work / "manifest.json", exp.paths.obs / f"{stem}.errors.json")
        os.replace(staged, exp.paths.obs / f"{stem}.obs_seq")
    return provenance
