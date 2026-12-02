"""Ad-hoc DAG runs: an in-memory ``tradingo.dag.DAG`` executed on the Celery workers.

A *run* is a research namespace (``research.<run_name>.``); a *job* is one DAG submitted
into it. The live ``DAGRun`` is held in this process, which also dispatches downstream
steps, and is snapshotted to ``<TP_RESEARCH_RUN_HOME>/jobs/<job_id>.json``. If the server
restarts, steps already sent to Celery finish but nothing further is dispatched: the job
shows as ``interrupted`` and can be resubmitted with ``force_rerun=False``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pathlib
import random
import re
import string
import threading
import time
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from tradingo_mcp import arctic as _arctic
from tradingo_mcp import config_io, run_space

logger = logging.getLogger(__name__)

MAX_ACTIVE_JOBS = int(os.environ.get("TP_MCP_MAX_ACTIVE_JOBS", "20"))
MAX_STEPS = int(os.environ.get("TP_MCP_MAX_STEPS", "5000"))
_MAX_LISTED_STEPS = 500
_TRACEBACK_LINES = 40
_SNAPSHOT_SECONDS = 1.0

_LOCK = threading.RLock()
_ACTIVE: dict[str, tuple[Any, dict[str, Any]]] = {}  # job_id -> (DAGRun, manifest)


def _jobs_dir() -> pathlib.Path:
    root = os.environ.get("TP_RESEARCH_RUN_HOME", "/opt/research/runs")
    return pathlib.Path(root) / "jobs"


def _now() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def _job_path(job_id: str) -> pathlib.Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", job_id):
        raise ValueError(f"invalid job_id '{job_id}'")
    return _jobs_dir() / f"{job_id}.json"


def _save(manifest: dict[str, Any]) -> None:
    path = _job_path(manifest["job_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, default=str), encoding="utf-8")
    tmp.replace(path)


def _manifests(run_name: str | None = None) -> list[dict[str, Any]]:
    """Job manifests, oldest first."""
    found = []
    for path in _jobs_dir().glob("*.json"):
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except OSError, ValueError:
            continue
        if run_name is None or manifest.get("run_name") == run_name:
            found.append(manifest)
    return sorted(found, key=lambda m: m["submitted_at"])


# ---------------------------------------------------------------------------
# Resume: which steps need not run again
# ---------------------------------------------------------------------------


def _iso(value: pd.Timestamp | None) -> str | None:
    return None if value is None else value.isoformat()


def _fingerprint(task: Any, step: tuple[Any, ...]) -> str:
    from tradingo.worker import serialize_task

    payload = [serialize_task(task), _iso(step[1]), _iso(step[2])]
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def _overlap(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Do two step records cover any common time? No window means everything."""
    if not (a["start_date"] and a["end_date"] and b["start_date"] and b["end_date"]):
        return True
    return bool(a["start_date"] < b["end_date"] and b["start_date"] < a["end_date"])


def _symbol_exists(key: list[str]) -> bool:
    library, symbol = key
    ac = _arctic.arctic_client()
    return library in ac.list_libraries() and ac.get_library(library).has_symbol(symbol)


def _reusable(
    history: list[dict[str, Any]], task_name: str, start: Any, end: Any, mark: str
) -> dict[str, Any] | None:
    """The earlier success of exactly this step, if its output is still current."""
    attempts = [
        r
        for r in history
        if (r["task_name"], r["start_date"], r["end_date"]) == (task_name, start, end)
        and r["status"] in ("SUCCESS", "FAILED")
    ]
    if not attempts:
        return None
    last = attempts[-1]
    if last["status"] != "SUCCESS" or last["fingerprint"] != mark:
        return None
    reads = {tuple(k) for k in last["reads"]}
    writes = {tuple(k) for k in last["writes"]}
    for other in history:
        if (other.get("done_at") or "") <= last["done_at"] or not _overlap(last, other):
            continue
        written = {tuple(k) for k in other["writes"]}
        # an input has changed since, or something else overwrote the output
        if written & reads or (written & writes and other["fingerprint"] != mark):
            return None
    if not all(_symbol_exists(k) for k in last["writes"]):
        return None
    return last


# ---------------------------------------------------------------------------
# Snapshots
# ---------------------------------------------------------------------------


def _trim(text: str | None) -> str | None:
    return None if text is None else "\n".join(text.splitlines()[-_TRACEBACK_LINES:])


def _status(dag_run: Any) -> str:
    if not dag_run.is_done:
        return "stopping" if dag_run.stop_requested else "running"
    if dag_run.stop_requested:
        return "stopped"
    summary = dag_run.summary()
    if summary["completed"] == summary["total"] and not dag_run.errors:
        return "success"
    return "failed"


def _snapshot(dag_run: Any, manifest: dict[str, Any]) -> None:
    """Copy the DAGRun's current state into its manifest and save it."""
    with _LOCK:
        status = _status(dag_run)  # before the steps: "done" implies they're final
        records = {
            (r["task_name"], r["start_date"], r["end_date"]): r
            for r in manifest["steps"]
        }
        for row in dag_run.steps():
            record = records[
                (row["task_name"], _iso(row["start_date"]), _iso(row["end_date"]))
            ]
            if record["skipped"]:
                continue
            record.update(
                status=row["status"],
                task_id=row["task_id"],
                error=row["error"],
                traceback=_trim(row["traceback"]),
            )
            if row["status"] in ("SUCCESS", "FAILED") and not record["done_at"]:
                record["done_at"] = _now()
        manifest["status"] = status
        manifest["errors"] = [f"{type(e).__name__}: {e}" for e in dag_run.errors][:20]
        if dag_run.is_done and not manifest["finished_at"]:
            manifest["finished_at"] = _now()
        _save(manifest)


def _reap() -> None:
    """Write the final snapshot of finished jobs and forget their DAGRun."""
    with _LOCK:
        for job_id, (dag_run, manifest) in list(_ACTIVE.items()):
            if dag_run.is_done:
                _snapshot(dag_run, manifest)
                del _ACTIVE[job_id]


def _watch(job_id: str) -> None:
    """Keep a job's manifest on disk current until it finishes."""
    while True:
        try:
            with _LOCK:
                if job_id not in _ACTIVE:  # already reaped
                    return
                dag_run, manifest = _ACTIVE[job_id]
                done = dag_run.is_done  # before the snapshot, so it's the final one
                _snapshot(dag_run, manifest)
                if done:
                    del _ACTIVE[job_id]
                    return
        except Exception:
            logger.exception("could not save job %s", job_id)
        time.sleep(_SNAPSHOT_SECONDS)


def _recover(manifest: dict[str, Any]) -> dict[str, Any]:
    """A job another server process was dispatching: report what Celery knows."""
    if manifest["status"] not in ("running", "stopping", "interrupted"):
        return manifest
    from tradingo.worker import require_celery

    for record in manifest["steps"]:
        if record["status"] != "SUBMITTED" or not record["task_id"]:
            continue
        try:
            result = require_celery().AsyncResult(record["task_id"])
            state = result.state
            if state == "SUCCESS":
                record.update(status="SUCCESS", done_at=_now())
            elif state in ("FAILURE", "REVOKED"):
                record.update(status="FAILED", done_at=_now(), error=str(result.result))
        except Exception:
            logger.warning("could not query task %s", record["task_id"], exc_info=True)
    manifest["status"] = "interrupted"
    _save(manifest)
    return manifest


def _load(job_id: str) -> dict[str, Any]:
    with _LOCK:
        if job_id in _ACTIVE:
            dag_run, manifest = _ACTIVE[job_id]
            _snapshot(dag_run, manifest)
            return manifest
        path = _job_path(job_id)
        if not path.exists():
            raise FileNotFoundError(f"No job '{job_id}' (see list_dag_runs)")
        return _recover(json.loads(path.read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# Submit
# ---------------------------------------------------------------------------


def submit(
    run_name: str,
    config_yaml: str | None = None,
    base_config: str | None = None,
    variables: dict[str, Any] | None = None,
    overrides: dict[str, Any] | None = None,
    tasks: list[str] | None = None,
    with_deps: bool | int = True,
    skip_deps: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    batch_interval: str | None = None,
    batch_mode: str = "stepped",
    force_rerun: bool = True,
    clean: bool = False,
    read_from_source: list[str] | None = None,
    validate_only: bool = False,
) -> dict[str, Any]:
    """Namespace a config under ``research.<run_name>.`` and dispatch it to Celery."""
    from tradingo.cli import parse_interval
    from tradingo.dag import DAG, BatchMode, generate_intervals

    run_space.check_run_name(run_name)
    variables = dict(variables or {})
    start = run_space.utc_timestamp(start_date) if start_date else None
    end = run_space.utc_timestamp(end_date) if end_date else None
    if start is not None:
        variables.setdefault("data_interval_start", start.isoformat())
    if end is not None:
        variables.setdefault("data_interval_end", end.isoformat())

    interval = parse_interval(batch_interval) if batch_interval else None
    if interval is not None:
        BatchMode(batch_mode)
        if start is None or end is None or start >= end:
            raise ValueError("batch_interval needs start_date < end_date")
        if interval <= pd.Timedelta(0):
            raise ValueError("batch_interval must be positive")

    config = run_space.render_config(config_yaml, base_config, variables, overrides)
    warnings = run_space.prune_dependencies(config)
    dag = DAG.from_config(config)
    if not dag:
        raise ValueError("The config defines no enabled tasks")

    if tasks:
        targets, depth = list(tasks), with_deps
    else:  # the whole DAG: everything the leaves need
        depended_on = {dep for task in dag.values() for dep in task.dependency_names}
        targets, depth = [name for name in dag if name not in depended_on], True
        if not targets:
            raise ValueError("The config's dependencies are circular")
    pattern = re.compile(skip_deps) if skip_deps else None
    targets, selected = dag.select_tasks(targets, depth, pattern)
    missing = set(targets) - set(selected)
    if missing:
        raise ValueError(f"Circular dependency involving: {', '.join(sorted(missing))}")

    for name in selected:
        for unit in run_space.units_of(dag[name]):
            if reason := config_io.blocked_function(unit.function_name):
                raise ValueError(f"Task '{unit.name}': {reason}")

    if interval is not None:
        assert start is not None and end is not None
        n_steps = len(selected) * len(generate_intervals(start, end, interval))
    else:
        n_steps = len(selected)
    if n_steps > MAX_STEPS:
        raise ValueError(f"{n_steps} steps exceeds the limit of {MAX_STEPS}")

    _reap()  # finished jobs must be on disk before their history is read
    history_jobs = _manifests(run_name)
    run_outputs = {
        (o["library"], o["symbol"]) for job in history_jobs for o in job["outputs"]
    }
    space = run_space.namespace_dag(
        dag, run_name, selected, run_outputs, read_from_source or ()
    )

    plan: dict[str, Any] = {
        "run_name": run_name,
        "prefix": run_space.run_prefix(run_name),
        "tasks": [
            {
                "name": name,
                "depends_on": [
                    d for d in dag[name].dependency_names if d in set(selected)
                ],
                "functions": [u.function_name for u in run_space.units_of(dag[name])],
            }
            for name in selected
        ],
        "n_steps": n_steps,
        "outputs": space.outputs,
        "inputs": space.inputs,
        "warnings": warnings + space.warnings,
    }
    if validate_only:
        return {"status": "validated", **plan}

    kwargs: dict[str, Any] = {"dry_run": False}
    if start is not None:
        kwargs["start_date"] = start
    if end is not None:
        kwargs["end_date"] = end
    if clean:
        kwargs["clean"] = True

    job_id = "{}-{}-{}".format(
        run_name,
        datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%S"),
        "".join(random.choices(string.ascii_lowercase + string.digits, k=4)),
    )
    history = [record for job in history_jobs for record in job["steps"]]
    marks: dict[tuple[str, str | None, str | None], str] = {}
    reused: dict[tuple[str, str | None, str | None], dict[str, Any]] = {}

    def skip(step: tuple[Any, ...]) -> bool:
        key = (step[0], _iso(step[1]), _iso(step[2]))
        marks[key] = _fingerprint(dag[step[0]], step)
        if force_rerun or clean:
            return False
        if previous := _reusable(history, *key, marks[key]):
            reused[key] = previous
            return True
        return False

    with _LOCK:
        if len(_ACTIVE) >= MAX_ACTIVE_JOBS:
            raise ValueError(f"{MAX_ACTIVE_JOBS} jobs are already running")
        writing = {(o["library"], o["symbol"]) for o in space.outputs}
        for other_id, (_, other) in _ACTIVE.items():
            if clash := writing & {
                (o["library"], o["symbol"]) for o in other["outputs"]
            }:
                library, symbol = sorted(clash)[0]
                raise ValueError(
                    f"Job '{other_id}' is still writing {library}/{symbol}. "
                    "ArcticDB allows one writer per symbol: wait for it or stop it."
                )

        if interval is None:
            dag_run = dag.run_celery(
                targets,
                run_dependencies=depth,
                skip_deps=pattern,
                background=True,
                skip=skip,
                **kwargs,
            )
        else:
            dag_run = dag.run_batched_celery(
                targets,
                run_dependencies=depth,
                skip_deps=pattern,
                batch_interval=interval,
                batch_mode=batch_mode,
                skip=skip,
                **kwargs,
            )

        records = []
        for row in dag_run.steps():
            step = (row["task_name"], row["start_date"], row["end_date"])
            key = (step[0], _iso(step[1]), _iso(step[2]))
            previous = reused.get(key)
            # the skip callback isn't consulted below a step that has to run
            mark = marks.get(key) or _fingerprint(dag[step[0]], step)
            skipped = previous is not None and row["task_id"] is None
            records.append(
                {
                    "task_name": key[0],
                    "start_date": key[1],
                    "end_date": key[2],
                    "status": "SUCCESS" if skipped else "PENDING",
                    "skipped": skipped,
                    "task_id": None,
                    "error": None,
                    "traceback": None,
                    "done_at": previous["done_at"] if skipped and previous else None,
                    "fingerprint": mark,
                    "reads": sorted(space.reads.get(key[0], set())),
                    "writes": sorted(space.writes.get(key[0], set())),
                }
            )
        manifest: dict[str, Any] = {
            "job_id": job_id,
            **plan,
            "status": "running",
            "submitted_at": _now(),
            "finished_at": None,
            "request": {
                "base_config": base_config,
                "config_yaml": config_yaml,
                "variables": variables,
                "overrides": overrides,
                "tasks": tasks,
                "with_deps": with_deps,
                "skip_deps": skip_deps,
                "start_date": start_date,
                "end_date": end_date,
                "batch_interval": batch_interval,
                "batch_mode": batch_mode,
                "force_rerun": force_rerun,
                "clean": clean,
                "read_from_source": read_from_source,
            },
            "steps": records,
            "errors": [],
        }
        _ACTIVE[job_id] = (dag_run, manifest)
        _snapshot(dag_run, manifest)

    threading.Thread(target=_watch, args=(job_id,), daemon=True, name=job_id).start()
    return {"job_id": job_id, "status": manifest["status"], **plan}


# ---------------------------------------------------------------------------
# Query / control
# ---------------------------------------------------------------------------


def _counts(steps: list[dict[str, Any]]) -> dict[str, int]:
    counts = {
        "total": len(steps),
        "completed": 0,
        "skipped": 0,
        "submitted": 0,
        "failed": 0,
        "not_started": 0,
    }
    names = {"SUCCESS": "completed", "SUBMITTED": "submitted", "FAILED": "failed"}
    for record in steps:
        counts[names.get(record["status"], "not_started")] += 1
        counts["skipped"] += record["skipped"]
    return counts


def _brief(record: dict[str, Any]) -> dict[str, Any]:
    keys = ("task_name", "start_date", "end_date", "status", "skipped", "task_id")
    return {k: record[k] for k in keys}


def get(job_id: str, include_steps: bool = False) -> dict[str, Any]:
    manifest = _load(job_id)
    with _LOCK:
        steps = manifest["steps"]
        failed = [r for r in steps if r["status"] == "FAILED"]
        running = [r for r in steps if r["status"] == "SUBMITTED"]
        per_task: dict[str, list[dict[str, Any]]] = {}
        for record in steps:
            per_task.setdefault(record["task_name"], []).append(record)
        out = {
            k: manifest[k]
            for k in (
                "job_id",
                "run_name",
                "status",
                "submitted_at",
                "finished_at",
                "errors",
                "warnings",
                "outputs",
            )
        }
        out["summary"] = _counts(steps)
        out["tasks"] = {name: _counts(records) for name, records in per_task.items()}
        out["running"] = [_brief(r) for r in running[:50]]
        out["failed"] = [
            {**_brief(r), "error": r["error"], "traceback": r["traceback"]}
            for r in failed[:10]
        ]
        if include_steps:
            out["steps"] = [_brief(r) for r in steps[:_MAX_LISTED_STEPS]]
    return out


def is_active(job_id: str) -> bool:
    with _LOCK:
        return job_id in _ACTIVE and not _ACTIVE[job_id][0].is_done


def list_jobs(run_name: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
    result = []
    for manifest in reversed(_manifests(run_name)):
        manifest = _load(manifest["job_id"])
        result.append(
            {
                "job_id": manifest["job_id"],
                "run_name": manifest["run_name"],
                "status": manifest["status"],
                "submitted_at": manifest["submitted_at"],
                "finished_at": manifest["finished_at"],
                "tasks": [t["name"] for t in manifest["tasks"]],
                "summary": _counts(manifest["steps"]),
            }
        )
        if len(result) >= limit:
            break
    return result


def stop(job_id: str, timeout: float = 5.0) -> dict[str, Any]:
    """Revoke the job's in-flight tasks and dispatch nothing further."""
    with _LOCK:
        active = _ACTIVE.get(job_id)
    if active:
        dag_run = active[0]
        stopped = dag_run.stop()
        deadline = time.monotonic() + timeout
        while not dag_run.is_done and time.monotonic() < deadline:
            time.sleep(0.05)
    else:
        from tradingo.worker import require_celery

        manifest = _load(job_id)
        stopped = 0
        if manifest["status"] == "interrupted":
            for record in manifest["steps"]:
                if record["status"] == "SUBMITTED" and record["task_id"]:
                    require_celery().control.revoke(record["task_id"], terminate=True)
                    record.update(status="FAILED", error="stopped", done_at=_now())
                    stopped += 1
            manifest["status"] = "stopped"
            _save(manifest)
    return {"stopped_tasks": stopped, **get(job_id)}


# ---------------------------------------------------------------------------
# A run's symbols
# ---------------------------------------------------------------------------


def list_run_symbols(run_name: str, regex: str = "") -> dict[str, Any]:
    """What the run has written, and what its jobs declared but isn't there."""
    prefix = run_space.run_prefix(run_name)
    match = re.compile(regex) if regex else None
    written_by = {
        (o["library"], o["symbol"]): (job["job_id"], o["task"])
        for job in _manifests(run_name)
        for o in job["outputs"]
    }
    found = []
    for library, symbols in sorted(_arctic.research_symbols(run_name).items()):
        for symbol in sorted(symbols):
            if match and not match.search(symbol):
                continue
            job_id, task = written_by.get((library, symbol), (None, None))
            found.append(
                {
                    "library": library,
                    "symbol": symbol,
                    "job_id": job_id,
                    "task": task,
                }
            )
    present = {(s["library"], s["symbol"]) for s in found}
    missing = [
        {"library": library, "symbol": symbol, "job_id": job_id, "task": task}
        for (library, symbol), (job_id, task) in sorted(written_by.items())
        if (library, symbol) not in present and (not match or match.search(symbol))
    ]
    return {
        "run_name": run_name,
        "prefix": prefix,
        "symbols": found,
        "not_written": missing,
    }


def read_run_symbol(
    run_name: str,
    library: str,
    symbol: str,
    start: str | None = None,
    end: str | None = None,
    columns: list[str] | None = None,
    tail: int = 100,
) -> dict[str, Any]:
    """Rows of one of the run's symbols; ``symbol`` may be given with or without prefix."""
    prefix = run_space.run_prefix(run_name)
    full = symbol if symbol.startswith(prefix) else prefix + symbol
    ac = _arctic.arctic_client()
    if library not in ac.list_libraries() or not ac.get_library(library).has_symbol(
        full
    ):
        raise FileNotFoundError(
            f"{library}/{full} doesn't exist (see list_run_symbols)"
        )
    kwargs: dict[str, Any] = {}
    if columns:
        kwargs["columns"] = columns
    if start or end:
        kwargs["date_range"] = (
            pd.Timestamp(start) if start else None,
            pd.Timestamp(end) if end else None,
        )
    data = ac.get_library(library).read(full, **kwargs).data
    if not isinstance(data, (pd.DataFrame, pd.Series)):
        return {"library": library, "symbol": full, "value": str(data)[:100_000]}
    rows = data.tail(max(1, min(tail, 5000)))
    return {
        "library": library,
        "symbol": full,
        "total_rows": len(data),
        "returned_rows": len(rows),
        "data": json.loads(rows.to_json(orient="split", date_format="iso")),
    }


def delete_run(run_name: str) -> dict[str, Any]:
    """Delete every symbol under ``research.<run_name>.`` and the run's job records."""
    run_space.check_run_name(run_name)
    with _LOCK:
        _reap()
        busy = [
            job_id
            for job_id, (_, manifest) in _ACTIVE.items()
            if manifest["run_name"] == run_name
        ]
        if busy:
            raise ValueError(f"Stop or wait for these jobs first: {', '.join(busy)}")
        deleted = _arctic.delete_research_symbols(run_name)
        jobs = _manifests(run_name)
        for manifest in jobs:
            _job_path(manifest["job_id"]).unlink(missing_ok=True)
    return {"run_name": run_name, "deleted_symbols": deleted, "deleted_jobs": len(jobs)}
