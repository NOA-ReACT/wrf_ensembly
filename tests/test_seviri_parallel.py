import os
from pathlib import Path
import subprocess
import threading
from types import SimpleNamespace

import pandas as pd
import pytest

from wrf_ensembly import config
from wrf_ensembly.observations import seviri_errors
from test_seviri_height import hook_fixture


def parallel_budget(monkeypatch):
    monkeypatch.setenv("SLURM_NTASKS", "2")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "1")
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1})


def test_parallel_results_match_serial_and_workers_overlap(tmp_path, monkeypatch):
    exp, base = hook_fixture(tmp_path, monkeypatch)
    parallel_budget(monkeypatch)
    seviri_errors.update_errors(exp, 0)
    serial = (exp.paths.obs / "cycle_000.obs_seq").read_bytes()
    serial_diagnostics = pd.read_csv(exp.paths.obs / "cycle_000.errors.csv")
    original_run = seviri_errors._run
    barrier = threading.Barrier(2)
    threads = set()
    lock = threading.Lock()

    def run(command, cwd):
        if Path(command[0]).name == "perfect_model_obs" and cwd.name.endswith("_clear"):
            with lock:
                threads.add(threading.get_ident())
            # Proves actual overlap without relying on wall-time speedups.
            barrier.wait(timeout=10)
        return original_run(command, cwd)

    monkeypatch.setattr(seviri_errors, "_run", run)
    exp.cfg.observations.seviri_errors.diagnostic_workers = 2
    result = seviri_errors.update_errors(exp, 0)
    assert len(threads) == 2
    assert result["diagnostic_execution"]["effective_workers"] == 2
    assert len(result["diagnostic_execution"]["member_elapsed_seconds"]) == 2
    assert (exp.paths.obs / "cycle_000.obs_seq").read_bytes() == serial
    parallel = pd.read_csv(exp.paths.obs / "cycle_000.errors.csv")
    assert parallel.equals(serial_diagnostics)
    assert parallel.pressure_member_000_Pa.eq(30000).all()
    assert parallel.pressure_member_001_Pa.eq(20000).all()
    assert base.read_bytes() == b"immutable observations"


def test_failed_parallel_member_does_not_publish_and_cleans_work(tmp_path, monkeypatch):
    exp, base = hook_fixture(tmp_path, monkeypatch)
    parallel_budget(monkeypatch)
    exp.cfg.observations.seviri_errors.diagnostic_workers = 2
    output = exp.paths.obs / "cycle_000.obs_seq"
    output.write_bytes(b"previous complete sequence")
    old_run = seviri_errors._run

    def run(command, cwd):
        if cwd.name == "member_001_all":
            raise RuntimeError("member failed")
        old_run(command, cwd)

    monkeypatch.setattr(seviri_errors, "_run", run)
    with pytest.raises(RuntimeError, match="member failed"):
        seviri_errors.update_errors(exp, 0)
    assert output.read_bytes() == b"previous complete sequence"
    assert base.read_bytes() == b"immutable observations"
    assert not list(exp.paths.obs.glob(".cycle_000-errors-*"))
    assert not (exp.paths.obs / "cycle_000.errors.json").exists()


def test_parallel_without_height_assignment_preserves_original_pressures(
    tmp_path, monkeypatch
):
    exp, _ = hook_fixture(tmp_path, monkeypatch)
    parallel_budget(monkeypatch)
    exp.cfg.observations.seviri_errors.flow_dependent_pressure = False
    exp.cfg.observations.seviri_errors.diagnostic_workers = 2
    result = seviri_errors.update_errors(exp, 0)
    assert result["diagnostic_execution"]["effective_workers"] == 2
    frame = pd.read_csv(exp.paths.obs / "cycle_000.errors.csv")
    assert "updated_pressure_Pa" not in frame
    assert frame.vertical.tolist() == [30000.0, 50000.0]


def test_thread_limits_are_per_child_and_parent_environment_unchanged(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    seen = {}

    def run(*args, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", run)
    seviri_errors._run(["perfect_model_obs"], tmp_path)
    for name, value in seviri_errors.SINGLE_THREAD_ENV.items():
        assert seen["env"][name] == value
    assert os.environ["OMP_NUM_THREADS"] == "8"


def test_worker_count_caps_member_affinity_and_slurm_budget(monkeypatch):
    parallel_budget(monkeypatch)
    assert seviri_errors.diagnostic_worker_count(10, 10) == 2
    assert seviri_errors.diagnostic_worker_count(10, 1) == 1
    monkeypatch.setenv("SLURM_NTASKS", "32")
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(64)))
    assert seviri_errors.diagnostic_worker_count(32, 10) == 10
    assert seviri_errors.diagnostic_worker_count(64, 40) == 32
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "2")
    assert seviri_errors.diagnostic_worker_count(64, 40) == 16


@pytest.mark.parametrize("workers", [0, -1, 1.5, True])
def test_invalid_worker_configuration(workers):
    with pytest.raises(ValueError, match="positive integer"):
        config.SeviriErrorsConfig(diagnostic_workers=workers)
