"""Tests for ad-hoc DAG runs: namespacing, dispatch, resume, stop and cleanup.

Celery is replaced by an app that runs the real worker task in process, after a JSON
round trip of exactly what would travel over the broker.
"""

from __future__ import annotations

import asyncio
import json
import sys
import textwrap
import time
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import arcticdb as adb
import pandas as pd
import pytest
from tradingo import cli, worker  # noqa: F401 (cli subclasses Arctic on import)

from tradingo_mcp import arctic, jobs, run_space, server

HELPERS = "mcp_job_helpers"
CALLS: list[str] = []
FAIL: set[str] = set()


def _scale(close: pd.DataFrame, factor: float, label: str = "scale") -> pd.DataFrame:
    CALLS.append(label)
    if label in FAIL:
        raise RuntimeError(f"{label} exploded")
    return close * factor


_module = types.ModuleType(HELPERS)
_module.scale = _scale  # type: ignore[attr-defined]
sys.modules[HELPERS] = _module


class _Result:
    count = 0

    def __init__(self, spec: Any, kwargs: Any) -> None:
        _Result.count += 1
        self.id = f"task-{_Result.count}"
        self.state = "SUCCESS"
        self.result: Any = None
        self.traceback: str | None = None
        try:
            worker.run_tradingo_task.run(spec, kwargs)
        except Exception as exc:
            self.state, self.result = "FAILURE", exc
            self.traceback = f"Traceback: {exc}"

    def ready(self) -> bool:
        return self.state != "PENDING"

    def failed(self) -> bool:
        return self.state == "FAILURE"


class _InProcessCelery:
    def __init__(self) -> None:
        self.control = MagicMock()

    def send_task(self, name: str, args: list[Any], queue: str) -> _Result:
        assert name == "tradingo.run_task"
        spec, kwargs = json.loads(json.dumps(args, default=str))
        return _Result(spec, kwargs)


@pytest.fixture(autouse=True)
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> adb.Arctic:
    uri = f"lmdb://{tmp_path / 'arctic'}"
    monkeypatch.setenv("TP_ARCTIC_URI", uri)
    monkeypatch.setenv("TP_RESEARCH_RUN_HOME", str(tmp_path / "runs"))
    monkeypatch.setenv("TP_CONFIG_HOME", str(tmp_path / "config"))
    ac = adb.Arctic(uri)
    monkeypatch.setattr(arctic, "_ARCTIC", ac)
    monkeypatch.setattr(worker, "app", _InProcessCelery())
    # one connection per process: LMDB must not be opened twice
    monkeypatch.setattr("arcticdb.Arctic", lambda _uri: ac)
    monkeypatch.setattr(jobs, "_SNAPSHOT_SECONDS", 0.01)
    CALLS.clear()
    FAIL.clear()
    index = pd.date_range("2024-01-01", periods=10, tz="UTC")
    ac.get_library("prices", create_if_missing=True).write(
        "uni.close", pd.DataFrame({"A": range(1, 11)}, index=index, dtype=float)
    )
    return ac


CONFIG = f"""
signals.uni:
  function: {HELPERS}.scale
  symbols_in: {{close: "prices/uni.close"}}
  symbols_out: ["signals/uni"]
  params: {{factor: 2, label: signal}}
portfolio.uni:
  depends_on: [signals.uni]
  function: {HELPERS}.scale
  symbols_in: {{close: "signals/uni"}}
  symbols_out: ["portfolio/uni"]
  params: {{factor: 10, label: portfolio}}
"""


def _wait(job_id: str) -> dict[str, Any]:
    deadline = time.monotonic() + 30
    while jobs.is_active(job_id):
        assert time.monotonic() < deadline, "job didn't finish"
        time.sleep(0.01)
    return jobs.get(job_id, include_steps=True)


def _run(run_name: str = "look24", config: str = CONFIG, **kwargs: Any) -> Any:
    return _wait(jobs.submit(run_name, config_yaml=config, **kwargs)["job_id"])


def _last(ac: adb.Arctic, library: str, symbol: str) -> float:
    return float(ac.get_library(library).read(symbol).data["A"].iloc[-1])


def test_runs_the_whole_dag_inside_the_run(env: adb.Arctic) -> None:
    result = _run()

    assert result["status"] == "success", result
    assert CALLS == ["signal", "portfolio"]
    assert _last(env, "signals", "research.look24.uni") == 20
    # the second task read the run's signal, not a production one
    assert _last(env, "portfolio", "research.look24.uni") == 200
    assert env.get_library("signals").list_symbols() == ["research.look24.uni"]


def test_validate_only_reports_the_rewrite_and_runs_nothing() -> None:
    plan = jobs.submit("v", config_yaml=CONFIG, validate_only=True)

    assert plan["status"] == "validated"
    assert [(i["symbol"], i["source"]) for i in plan["inputs"]] == [
        ("uni.close", "original"),
        ("research.v.uni", "run"),
    ]
    assert [o["symbol"] for o in plan["outputs"]] == ["research.v.uni"] * 2
    assert CALLS == [] and jobs.list_jobs() == []


def test_jobs_sent_one_at_a_time_chain_through_the_run(env: adb.Arctic) -> None:
    _run(tasks=["signals.uni"])
    portfolio_only = textwrap.dedent(f"""
        portfolio.uni:
          depends_on: [signals.uni]
          function: {HELPERS}.scale
          symbols_in: {{close: "signals/uni"}}
          symbols_out: ["portfolio/uni"]
          params: {{factor: 100}}
        """)

    result = _run(config=portfolio_only)

    assert result["status"] == "success", result
    assert "ignored" in result["warnings"][0]
    assert _last(env, "portfolio", "research.look24.uni") == 2000


def test_subset_without_the_producer_reads_the_original(env: adb.Arctic) -> None:
    env.get_library("signals", create_if_missing=True).write(
        "uni", env.get_library("prices").read("uni.close").data * 7
    )

    result = _run(tasks=["portfolio.uni"], with_deps=False)

    assert result["status"] == "success", result
    assert any("not selected" in w for w in result["warnings"])
    assert _last(env, "portfolio", "research.look24.uni") == 700


def test_overrides_and_base_config(tmp_path: Path, env: adb.Arctic) -> None:
    home = tmp_path / "config"
    home.mkdir()
    (home / "strategy.yaml").write_text(
        CONFIG.replace("factor: 2,", "factor: {{ lookback }},")
    )

    with pytest.raises(ValueError, match="lookback.*variables"):
        jobs.submit("o", base_config="strategy.yaml")
    submitted = jobs.submit(
        "o",
        base_config="strategy.yaml",
        variables={"lookback": 3},
        overrides={"portfolio.uni": {"params": {"factor": 1000}}},
    )

    assert _wait(submitted["job_id"])["status"] == "success"
    assert _last(env, "portfolio", "research.o.uni") == 30_000
    assert run_space.list_strategy_configs() == ["strategy.yaml"]
    with pytest.raises(ValueError):
        run_space.read_strategy_config("../outside.yaml")


def test_existing_prefixes_are_composed(env: adb.Arctic) -> None:
    config = CONFIG.replace(
        'symbols_out: ["portfolio/uni"]',
        'symbols_out: ["portfolio/uni"]\n  publish_args: {symbol_prefix: "intraday."}',
    )

    assert _run(config=config)["status"] == "success"
    assert env.get_library("portfolio").list_symbols() == [
        "research.look24.intraday.uni"
    ]


def test_cannot_write_into_another_run() -> None:
    config = CONFIG.replace('["portfolio/uni"]', '["portfolio/research.other.uni"]')

    with pytest.raises(ValueError, match="another research run"):
        jobs.submit("mine", config_yaml=config)


@pytest.mark.parametrize("name", ["a.b", "", "../x", "a b"])
def test_bad_run_names(name: str) -> None:
    with pytest.raises(ValueError, match="run_name"):
        jobs.submit(name, config_yaml=CONFIG)


def test_order_placing_functions_are_refused_only_when_selected() -> None:
    config = CONFIG + textwrap.dedent("""
        trades.uni:
          depends_on: [portfolio.uni]
          function: tradingo.engine.ig.adjust_position_sizes
          symbols_in: {target_positions: "portfolio/uni"}
        """)

    with pytest.raises(ValueError, match="blocked"):
        jobs.submit("t", config_yaml=config)
    assert CALLS == []
    assert _run(config=config, tasks=["portfolio.uni"])["status"] == "success"


def test_failure_reports_traceback_and_resumes(env: adb.Arctic) -> None:
    FAIL.add("portfolio")
    failed = _run()

    assert failed["status"] == "failed"
    assert failed["failed"][0]["error"] == "RuntimeError: portfolio exploded"
    assert "exploded" in failed["failed"][0]["traceback"]

    FAIL.clear()
    CALLS.clear()
    resumed = _run(force_rerun=False)

    assert resumed["status"] == "success", resumed
    assert CALLS == ["portfolio"]
    assert resumed["summary"]["skipped"] == 1

    CALLS.clear()
    assert _run(force_rerun=False)["summary"]["skipped"] == 2
    assert CALLS == []
    _run()  # forced by default
    assert CALLS == ["signal", "portfolio"]


def test_resume_reruns_what_a_change_affects(env: adb.Arctic) -> None:
    _run()
    changed = CONFIG.replace("factor: 2,", "factor: 3,")
    CALLS.clear()

    _run(config=changed, force_rerun=False)

    assert CALLS == ["signal", "portfolio"]
    # going back must not trust the first job's record: the symbol was overwritten
    CALLS.clear()
    _run(force_rerun=False)
    assert CALLS == ["signal", "portfolio"]


def test_resume_reruns_after_upstream_ran_in_another_job() -> None:
    _run()
    _run(tasks=["signals.uni"])
    CALLS.clear()

    _run(tasks=["portfolio.uni"], with_deps=False, force_rerun=False)

    assert CALLS == ["portfolio"]


def test_resume_reruns_a_deleted_output(env: adb.Arctic) -> None:
    _run()
    env.get_library("portfolio").delete("research.look24.uni")
    CALLS.clear()

    _run(force_rerun=False)

    assert CALLS == ["portfolio"]


@pytest.mark.parametrize("mode", ["stepped", "task", "deps-first"])
def test_batched(env: adb.Arctic, mode: str) -> None:
    result = _run(
        batch_interval="5days",
        batch_mode=mode,
        start_date="2024-01-01",
        end_date="2024-01-11",
    )

    assert result["status"] == "success", result
    assert result["summary"]["total"] == (3 if mode == "deps-first" else 4)
    written = env.get_library("portfolio").read("research.look24.uni").data
    assert len(written) == 10


def test_stages(env: adb.Arctic) -> None:
    result = _run(config=CONFIG + "pipeline:\n  stage: [signals.uni, portfolio.uni]\n")

    assert result["status"] == "success", result
    assert result["summary"]["total"] == 1
    assert _last(env, "portfolio", "research.look24.uni") == 200


class _Held:
    def __init__(self) -> None:
        self.id = "held"
        self.state = "PENDING"

    def ready(self) -> bool:
        return False


def test_stop_and_clash(monkeypatch: pytest.MonkeyPatch) -> None:
    held = MagicMock()
    held.send_task.side_effect = lambda *a, **k: _Held()
    monkeypatch.setattr(worker, "app", held)
    job_id = jobs.submit("s", config_yaml=CONFIG)["job_id"]

    assert jobs.get(job_id)["status"] == "running"
    with pytest.raises(ValueError, match="still writing"):
        jobs.submit("s", config_yaml=CONFIG)
    with pytest.raises(ValueError, match="Stop or wait"):
        jobs.delete_run("s")
    result = jobs.stop(job_id)

    assert result["status"] == "stopped"
    assert result["stopped_tasks"] == 1
    assert result["summary"]["not_started"] == 1
    held.control.revoke.assert_called_once_with("held", terminate=True)


def test_job_of_a_restarted_server_is_interrupted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held = MagicMock()
    held.send_task.side_effect = lambda *a, **k: _Held()
    held.AsyncResult.return_value = types.SimpleNamespace(state="SUCCESS", result=None)
    monkeypatch.setattr(worker, "app", held)
    job_id = jobs.submit("r", config_yaml=CONFIG)["job_id"]
    dag_run, manifest = jobs._ACTIVE[job_id]
    jobs._snapshot(dag_run, manifest)
    saved = jobs._job_path(job_id).read_text()
    jobs.stop(job_id)
    while job_id in jobs._ACTIVE:
        time.sleep(0.01)
    jobs._job_path(job_id).write_text(saved)  # as the old process left it

    result = jobs.get(job_id)

    assert result["status"] == "interrupted"
    assert result["summary"]["completed"] == 1
    assert result["summary"]["not_started"] == 1


def test_query_and_delete_a_run(env: adb.Arctic) -> None:
    FAIL.add("portfolio")
    _run()

    symbols = jobs.list_run_symbols("look24")
    rows = jobs.read_run_symbol("look24", "signals", "uni", tail=2)

    assert [(s["library"], s["task"]) for s in symbols["symbols"]] == [
        ("signals", "signals.uni")
    ]
    assert [s["library"] for s in symbols["not_written"]] == ["portfolio"]
    assert rows["total_rows"] == 10 and rows["returned_rows"] == 2
    assert jobs.delete_run("look24") == {
        "run_name": "look24",
        "deleted_symbols": 1,
        "deleted_jobs": 1,
    }
    assert env.get_library("prices").list_symbols() == ["uni.close"]


def test_server_tools() -> None:
    async def call() -> Any:
        submitted = await server.mcp.call_tool(
            "submit_dag_run", {"run_name": "srv", "config_yaml": CONFIG}
        )
        job_id = json.loads(submitted[0].text)["job_id"]  # type: ignore[index,union-attr]
        done = await server.mcp.call_tool(
            "get_dag_run", {"job_id": job_id, "wait_seconds": 20}
        )
        return json.loads(done[0].text)  # type: ignore[index,union-attr]

    assert asyncio.run(call())["status"] == "success"
