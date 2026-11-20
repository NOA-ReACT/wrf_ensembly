"""Immutable timing events: concurrent writers never modify a shared record.

Serial commands and the diagnostics checkpoint materialize experiment-wide summaries.
Events are status facts, not another set of process logs.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
import time
from uuid import uuid4

from wrf_ensembly import utils


def utc_now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def stage(exp, name, cycle=None, *, member=None, kind="stage"):
    cfg = getattr(exp.cfg, "diagnostics", None)
    if cfg is None or not cfg.enabled or not cfg.record_stage_timings:
        yield
        return
    event = {
        "stage": name,
        "cycle": cycle,
        "member": member,
        "kind": kind,
        "attempt": uuid4().hex,
        "started_at_utc": utc_now(),
        "status": "running",
        "job_id": os.environ.get("SLURM_JOB_ID"),
    }
    path = exp.paths.status / "timings" / f"{event['attempt']}.json"
    utils.atomic_write_text(path, json.dumps(event) + "\n")
    start = time.perf_counter()
    try:
        yield event
    except BaseException as exc:
        event["status"] = (
            "success"
            if isinstance(exc, SystemExit) and exc.code in (0, None)
            else "failed"
        )
        raise
    else:
        if event["status"] != "failed":
            event["status"] = "success"
    finally:
        event.update(
            ended_at_utc=utc_now(), elapsed_seconds=time.perf_counter() - start
        )
        utils.atomic_write_text(path, json.dumps(event) + "\n")


def export_timings(exp):
    cfg = exp.cfg.diagnostics
    directory = exp.paths.data_diag
    directory.mkdir(parents=True, exist_ok=True)
    events = [
        json.loads(p.read_text())
        for p in sorted((exp.paths.status / "timings").glob("*.json"))
    ]
    groups = {}
    for e in events:
        key = (e["cycle"], e["stage"], e["kind"])
        groups.setdefault(key, []).append(e)
    scopes = {"setup": {}, "cycles": {}}
    for (cycle, name, kind), attempts in groups.items():
        # Latest attempt per member/serial invocation, retaining retry totals.
        latest = {}
        for e in sorted(attempts, key=lambda v: v["started_at_utc"]):
            latest[e.get("member")] = e
        selected = list(latest.values())
        start = min(e["started_at_utc"] for e in selected)
        ends = [e.get("ended_at_utc") for e in selected]
        end = max(ends) if all(ends) else None
        summary = {
            "kind": kind,
            "attempt_count": len(attempts),
            "failed_attempts": sum(e["status"] == "failed" for e in attempts),
            "status": "failed"
            if any(e["status"] == "failed" for e in selected)
            else "running"
            if any(e["status"] == "running" for e in selected)
            else "success",
            "started_at_utc": start,
            "ended_at_utc": end,
            "wall_seconds": (
                datetime.fromisoformat(end) - datetime.fromisoformat(start)
            ).total_seconds()
            if end
            else None,
        }
        if len(selected) == 1:
            summary["elapsed_seconds"] = selected[0].get("elapsed_seconds")
        target = (
            scopes["setup"]
            if cycle is None
            else scopes["cycles"].setdefault(str(cycle), {})
        )
        target[name] = summary
    members = []
    for stat, member in exp.state.get_all_runtime_statistics():
        row = {
            "cycle": stat.cycle,
            "member": member,
            "started_at_utc": stat.start.astimezone(timezone.utc).isoformat(),
            "ended_at_utc": stat.end.astimezone(timezone.utc).isoformat(),
            "elapsed_seconds": (stat.end - stat.start).total_seconds(),
        }
        saved = (
            exp.paths.status
            / "wrf_resources"
            / f"cycle_{stat.cycle:03d}_member_{member:03d}.json"
        )
        if saved.exists():
            row.update(json.loads(saved.read_text()))
        members.append(row)
    measured = {}
    for e in sorted(events, key=lambda v: v["started_at_utc"]):
        if e["stage"] == "wrf_integration":
            measured[(e["cycle"], e["member"])] = e
    for key, e in measured.items():
        members = [m for m in members if (m["cycle"], m["member"]) != key]
        row = {
            "cycle": key[0],
            "member": key[1],
            "started_at_utc": e["started_at_utc"],
            "ended_at_utc": e.get("ended_at_utc"),
            "elapsed_seconds": e.get("elapsed_seconds"),
            "status": e["status"],
        }
        resources = (
            exp.paths.status
            / "wrf_resources"
            / f"cycle_{key[0]:03d}_member_{key[1]:03d}.json"
        )
        if resources.exists():
            row.update(json.loads(resources.read_text()))
        members.append(row)
    for cycle in sorted({m["cycle"] for m in members}):
        if "wrf_integration" in scopes["cycles"].get(str(cycle), {}):
            continue
        cohort = [m for m in members if m["cycle"] == cycle]
        start = min(m["started_at_utc"] for m in cohort)
        end = max(m["ended_at_utc"] for m in cohort)
        scopes["cycles"].setdefault(str(cycle), {})["wrf_integration"] = {
            "started_at_utc": start,
            "ended_at_utc": end,
            "wall_seconds": (
                datetime.fromisoformat(end) - datetime.fromisoformat(start)
            ).total_seconds(),
            "completed_members": len(cohort),
            "status": "success"
            if len(cohort) == exp.cfg.assimilation.n_members
            else "incomplete",
        }
    if cfg.record_stage_timings:
        utils.atomic_write_text(
            directory / "cycle_timings.json",
            json.dumps(
                {
                    "version": 1,
                    "note": "Execution timings, not queue time. Parallel wall envelopes include internal gaps; command/stage/substage intervals overlap and must not be added.",
                    **scopes,
                },
                indent=2,
            )
            + "\n",
        )
    if cfg.record_wrf_member_timings:
        utils.atomic_write_text(
            directory / "wrf_member_timings.json",
            json.dumps({"members": members}, indent=2) + "\n",
        )
