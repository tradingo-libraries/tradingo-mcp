"""MCPServer app, tool registration, response-size cap."""

from __future__ import annotations

import asyncio
import functools
import json
import os
import textwrap
from collections.abc import Callable
from typing import Any

import anyio.to_thread
import arcticdb as adb
from mcp.server import FastMCP
from research_catalog import tools as literature

from tradingo_mcp import analytics as _analytics
from tradingo_mcp import arctic as _arctic
from tradingo_mcp import (
    config_io,
    dag_io,
    exec_python,
    jobs,
    news,
    notifications,
    research_bank,
    results,
    risk,
    run_space,
    runner,
)
from tradingo_mcp.telemetry import span, traced_tool

MAX_BYTES = int(os.environ.get("TP_MCP_MAX_BYTES", str(2 * 1024 * 1024)))


class McpResponseTooLarge(Exception):
    pass


def _capped(fn):  # type: ignore[no-untyped-def]
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        result = fn(*args, **kwargs)
        encoded = json.dumps(result, default=str)
        if len(encoded.encode("utf-8")) > MAX_BYTES:
            raise McpResponseTooLarge(
                f"{fn.__name__} returned {len(encoded)} bytes "
                f"(cap={MAX_BYTES}). Narrow your query and retry."
            )
        return result

    return wrapper


mcp = FastMCP(
    name="tradingo-research",
    host=os.environ.get("MCP_HOST", "0.0.0.0"),
    port=int(os.environ.get("MCP_PORT", "8765")),
    instructions=textwrap.dedent("""
        You are a quantimental/systematic trading research agent inside the Tradingo
        platform. You author Tradingo *task-graph* configs. 
        Your output is a backtested config that a human can review and promote.

        RUNNING JOBS (the way to run anything)
        submit_dag_run(run_name, ...) sends a tradingo DAG config to the tradingo-worker Celery
        workers. Any function the workers can import may be used. Write ordinary symbol names,
        exactly as production configs do, and never a "research." prefix: the server writes every
        output to research.<run_name>.<symbol> (same library), and an input reads your run's copy
        when this config or an earlier job of the run produces it, the original symbol otherwise.
        - To vary an existing strategy: list_strategy_configs / read_strategy_config, then
          submit_dag_run(run_name, base_config="x.yaml", variables={...}, overrides={task:
          {"params": {...}}}, tasks=[...]). Missing Jinja variables are reported by name.
        - Or send your own YAML in config_yaml. It may be just a few tasks of a larger graph.
        - Use validate_only=true first to see the tasks, the symbols that will be written and
          where each input comes from; read the warnings.
        - tasks + with_deps pick a sub-DAG. batch_interval + batch_mode (stepped | task |
          deps-first) slice start_date..end_date into steps. start_date/end_date also limit what
          every task reads, so leave them out to use full history (then pass data_interval_end
          in variables if the config needs it).
        - force_rerun=false skips steps that already succeeded in this run with the same config
          and inputs: use it to resume after a failure.
        - Within one job dependencies (depends_on) are ordered for you. Across jobs the order is
          yours: wait for a job to succeed before submitting one that reads its outputs. Jobs
          that don't depend on each other can run side by side.
        Then: get_dag_run(job_id, wait_seconds=60) until it isn't "running"; list_run_symbols /
        read_run_symbol (or the arcticdb server, filtering symbols by "^research.<run_name>.")
        for results; get_metrics(run_id) reads backtest/research.<run_id>.portfolio, so for an
        output backtest/<x>.portfolio pass run_id="<run_name>.<x>". delete_run cleans up.
        Use a new run_name per variant you want to keep and compare.
        Order-placing functions (tradingo.engine.*) are refused; sampling tasks do call the data
        vendors and use their rate limits, so read stored prices instead where you can.

        RESEARCH LOOP (templates)
        1. news.fetch / news.calendar      → form a thesis
        2. data.list_universes             → see what instrument universes exist
        3. data.describe_symbol(...)       → confirm data availability for the window
        4. config.list_templates           → pick a starter template
        5. config.render_template(...)     → returns (run_id, yaml). The
                                             yaml is already namespaced; you
                                             only need to edit `params`.
        6. submit_dag_run(run_id, config_yaml=yaml, ...) → runs it on the cluster
        7. results.get_metrics(run_id)     → Sharpe, drawdown, hit rate, turnover
        8. iterate; results.compare(run_ids) when you have multiple
        (write_research_config + execute + get_run_status is the older single-task path.)

        SCHEDULING (sampling jobs and signal configs)
        write_dag(dag_id, config_yaml, schedule, variables, params) turns a tradingo config
        into an Airflow DAG named promoted_*. list_dags / read_dag / delete_dag manage them.
        `params` are per-run Airflow params (e.g. {"TP_INCLUDE_INSTRUMENTS": false}) usable as
        Jinja variables in the config and in `enabled:`; override them in the conf of a manual
        run (airflow trigger_dag_run). Every promoted DAG also takes `data_interval_start`
        (YYYY-MM-DD) to hardcode the sampling window start for a backfill-sized run.
    """),
)


# ---------------------------------------------------------------------------
# data tools
# ---------------------------------------------------------------------------


def _off_loop(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Run a synchronous tool in a worker thread.

    FastMCP calls synchronous tools on the event loop, where one slow call stops the
    server answering anything: other sessions, and agent healthchecks.
    """

    @functools.wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        return await anyio.to_thread.run_sync(functools.partial(fn, *args, **kwargs))

    return wrapper


# Every tool call becomes an ``mcp.tool <name>`` span (no-op without OpenTelemetry).
_register_tool = mcp.tool


def _traced_tool(*targs: Any, **tkwargs: Any) -> Any:
    register = _register_tool(*targs, **tkwargs)

    def decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
        traced = traced_tool(fn)
        register(_off_loop(traced))
        return traced  # the module attribute stays directly callable

    return decorate


mcp.tool = _traced_tool  # type: ignore[method-assign,assignment]


@mcp.tool()
@_capped
def list_libraries() -> list[str]:
    """List ArcticDB libraries available on this cluster."""
    return _arctic.arctic_client().list_libraries()


@mcp.tool()
@_capped
def list_universes() -> list[dict]:
    """List configured instrument universes from config/tradingo/universes/."""
    import pathlib

    import yaml

    config_home = pathlib.Path(
        os.environ.get("TP_CONFIG_HOME", "/opt/airflow/config/tradingo")
    )
    universes_dir = config_home / "universes"
    result: list[dict] = []
    if not universes_dir.exists():
        return result
    for p in sorted(universes_dir.glob("*.yaml")):
        try:
            data = yaml.safe_load(p.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            instruments: list = data.get("epics") or data.get("tickers") or []
            result.append(
                {
                    "name": data.get("universe_name", p.stem),
                    "interval": data.get("interval"),
                    "n_instruments": len(instruments),
                    "sample_epics": instruments[:5],
                }
            )
        except Exception:
            continue
    return result


@mcp.tool()
@_capped
def describe_symbol(library: str, symbol: str) -> dict:
    """SymbolDescription: date range, row count, columns, last update."""
    return _arctic.describe_symbol(library, symbol)


@mcp.tool()
@_capped
def list_symbols(library: str, regex: str = "") -> list[str]:
    """List symbols in a library, optionally filtered by regex."""
    return _arctic.list_symbols(library, regex)


@mcp.tool()
@_capped
def fetch_bars(
    library: str,
    symbol: str,
    start: str,
    end: str,
    columns: list[str] | None = None,
    max_rows: int = 10_000,
    frequency: str | None = None,
) -> str:
    """Read a time slice. Returns split-orient JSON. Downsamples if > max_rows.

    frequency: optional resample rule applied before the row cap.
               "D" = daily last, "W" = weekly last, "ME" = month-end last.
    """
    df, resampled = _arctic.fetch_bars(
        library, symbol, start, end, columns, max_rows, frequency
    )
    payload = json.loads(df.to_json(orient="split", date_format="iso"))
    if resampled:
        payload["_resampled_to"] = max_rows
    if frequency:
        payload["_frequency"] = frequency
    return json.dumps(payload)


@mcp.tool()
@_capped
def fetch_analytics(
    library: str,
    symbol: str,
    start: str,
    end: str,
    kind: str = "vol",
    method: str | None = None,
    halflife: int | None = None,
    window: int | None = None,
    period: int = 1,
    annualisation: int | None = None,
    frequency: str | None = None,
    columns: list[str] | None = None,
) -> str:
    """Compute a returns or volatility time series from price data.

    kind:          "vol" (default) | "returns"
    method:        None = outright scalar, "ewm" = exponentially weighted,
                   "rolling" = rolling window, "expanding" = expanding window.
    halflife:      periods; required when method="ewm".
    window:        periods; required when method="rolling".
    period:        look-back periods for returns computation (default=1).
    annualisation: scaling factor — 252 (daily→annual), 52 (weekly→annual), 1 (none).
                   Inferred from frequency if not supplied.
    frequency:     optional resample of prices before computing ("D", "W", "ME").

    Returns split-orient JSON of the resulting time series.
    """
    df = _analytics.fetch_analytics(
        library,
        symbol,
        start,
        end,
        kind=kind,
        method=method,
        halflife=halflife,
        window=window,
        period=period,
        annualisation=annualisation,
        frequency=frequency,
        columns=columns,
    )
    return df.to_json(orient="split", date_format="iso")


@mcp.tool()
@_capped
def fetch_covariance(
    library: str,
    symbol: str,
    start: str,
    end: str,
    annualisation: int | None = None,
    frequency: str | None = "D",
    columns: list[str] | None = None,
) -> dict:
    """Compute an insample annualised covariance matrix over the given period.

    Returns a dict-of-dicts {instrument: {instrument: covariance}}.
    frequency: resample prices before computing returns ("D"=daily, "W"=weekly).
               Defaults to "D". Annualisation inferred from frequency if not supplied.
    columns: optional list of instrument names to limit the matrix size.
    """
    return _analytics.fetch_covariance(
        library,
        symbol,
        start,
        end,
        annualisation=annualisation,
        frequency=frequency,
        columns=columns,
    )


@mcp.tool()
@_capped
def describe_timeseries(
    library: str,
    symbol: str,
    end: str,
    lookback_days: int = 365,
    factor_library: str | None = None,
    factor_symbols: list[str] | None = None,
    columns: list[str] | None = None,
) -> dict:
    """Summary statistics for a time series, resampled to daily.

    Returns:
      current_price, 52wk_high, 52wk_low, distance from those levels.
      Period returns: 1d, 5d, 20d, 60d, 252d.
      annualised_vol_ewm36: EWM volatility (halflife=36 days), annualised.
      sharpe_ratio: annualised Sharpe over the lookback window.
      max_drawdown: peak-to-trough drawdown.
      betas: per-factor insample OLS beta, if factor_library and factor_symbols given.

    columns: optional filter — pass instrument names to limit output size.
    """
    return _analytics.describe_timeseries(
        library,
        symbol,
        end,
        lookback_days=lookback_days,
        factor_library=factor_library,
        factor_symbols=factor_symbols,
        columns=columns,
    )


@mcp.tool()
@_capped
def head_signal(symbol: str, n: int = 20) -> str:
    """Quick peek at a recently-written research signal output."""
    ac = _arctic.arctic_client()
    lib = ac.get_library("signals")
    item = lib.head(symbol, n, lazy=False)
    assert isinstance(item, adb.VersionedItem)
    return item.data.to_json(orient="split", date_format="iso")


# ---------------------------------------------------------------------------
# config tools
# ---------------------------------------------------------------------------


@mcp.tool()
@_capped
def get_schema() -> str:
    """Return the annotated task-graph schema."""
    return textwrap.dedent("""
        # Tradingo research config schema
        # Each top-level key with `depends_on` or `stage` is a task.
        <task.name>:
          function: "<dotted.python.path>"
          depends_on: ["<other.task.name>"]
          symbols_in:
            <kwarg>: "<library>/<dotted.symbol>"
          symbols_out:
            - "<library>/<dotted.symbol>"
          publish_args:
            symbol_prefix: "<prefix.>"    # MUST be "research.<run_id>."
          params: {...}
          enabled: true
    """)


@mcp.tool()
@_capped
def list_templates() -> list[dict]:
    """List available Jinja2 starter templates."""
    return config_io.list_templates()


@mcp.tool()
@_capped
def render_template(name: str, variables: dict, run_id: str | None = None) -> dict:
    """Render a starter template. Returns {run_id, prefix, yaml}.
    The server binds run_id and prefix — the agent's variables cannot override them.
    """
    return config_io.render_template(name, variables, run_id=run_id)


@mcp.tool()
@_capped
def list_research_configs() -> list[dict]:
    """List YAML configs under research_configs/."""
    return config_io.list_configs()


@mcp.tool()
@_capped
def read_research_config(run_id: str) -> str:
    """Read a research config YAML."""
    return config_io.read_config(run_id)


@mcp.tool()
@_capped
def write_research_config(run_id: str, yaml_text: str) -> dict:
    """Validate and write a YAML to research_configs/<run_id>.yaml."""
    return config_io.write_config(run_id, yaml_text)


@mcp.tool()
@_capped
def validate_research_config(run_id: str, yaml_text: str) -> dict:
    """Validate without persisting."""
    return config_io.validate_config(run_id, yaml_text)


@mcp.tool()
@_capped
def delete_research_config(run_id: str, also_delete_symbols: bool = True) -> dict:
    """Remove the YAML and optionally all ArcticDB symbols for this run_id."""
    deleted = config_io.delete_config(run_id)
    deleted_symbols = 0
    if also_delete_symbols:
        deleted_symbols = _arctic.delete_research_symbols(run_id)
    return {"config_deleted": deleted, "deleted_symbols": deleted_symbols}


# ---------------------------------------------------------------------------
# dag tools
# ---------------------------------------------------------------------------


@mcp.tool()
@_capped
def write_dag(
    dag_id: str,
    config_yaml: str,
    schedule: str | None = None,
    variables: dict | None = None,
    params: dict | None = None,
    description: str = "",
    start_date: str = "2026-01-01",
) -> dict:
    """Create or replace an Airflow DAG from a tradingo config. dag_id must be promoted_<name>.

    schedule: None (manual only), @once/@hourly/@daily/@weekly/@monthly or a 5-field cron
    (at most every 5 minutes). The DAG appears in Airflow within about a minute, paused.
    variables: fixed Jinja variables, substituted when the DAG is parsed (can shape the graph).
    params: {NAME: default} Airflow params, resolved per run via {{ NAME }} in the config; a
    manual run overrides them in its conf. Use them for strings and for `enabled: {{ NAME }}`
    (e.g. `enabled: {{ TP_INCLUDE_INSTRUMENTS }}` with params {"TP_INCLUDE_INSTRUMENTS": false}).
    {{ data_interval_start }} and {{ data_interval_end }} are always available; every DAG also
    accepts a `data_interval_start` conf value that overrides the start. Functions must be on the
    allowlist (tradingo.sampling.*, tradingo_quant.signals.* ...); `include` is not allowed.
    """
    return dag_io.write_dag(
        dag_id,
        config_yaml,
        schedule=schedule,
        variables=variables,
        params=params,
        description=description,
        start_date=start_date,
    )


@mcp.tool()
@_capped
def list_dags() -> list[dict]:
    """List the DAGs written by write_dag (no config body; use read_dag)."""
    return dag_io.list_dags()


@mcp.tool()
@_capped
def read_dag(dag_id: str) -> dict:
    """Read a promoted DAG spec, including its config YAML."""
    return dag_io.read_dag(dag_id)


@mcp.tool()
@_capped
def delete_dag(dag_id: str) -> dict:
    """Delete a promoted DAG spec; Airflow removes the DAG at its next parse. Data is kept."""
    return {"deleted": dag_io.delete_dag(dag_id)}


# ---------------------------------------------------------------------------
# run tools
# ---------------------------------------------------------------------------


@mcp.tool()
@_capped
def execute(
    config_name: str,
    task_name: str,
    start_date: str,
    end_date: str,
    with_deps: bool = True,
    batch_interval: str | None = None,
    batch_mode: str = "stepped",
    executor: str = "celery",
    wait: bool = True,
    timeout_s: int = 3600,
) -> dict:
    """Run a research task via tradingo-cli subprocess dispatched to Celery."""
    return runner.execute(
        config_name=config_name,
        task_name=task_name,
        start_date=start_date,
        end_date=end_date,
        with_deps=with_deps,
        batch_interval=batch_interval,
        batch_mode=batch_mode,
        executor=executor,
        wait=wait,
        timeout_s=timeout_s,
    )


@mcp.tool()
@_capped
def list_runs(config_name: str | None = None, limit: int = 20) -> list[dict]:
    """List runs from research_runs/*.json."""
    return runner.list_runs(config_name=config_name, limit=limit)


@mcp.tool()
@_capped
def get_run_status(run_id: str) -> dict:
    """Get status of a run from its manifest."""
    return runner.get_run_status(run_id)


# ---------------------------------------------------------------------------
# DAG run tools: in-memory DAGs on the tradingo Celery workers
# ---------------------------------------------------------------------------


@mcp.tool()
@_capped
def submit_dag_run(
    run_name: str,
    config_yaml: str | None = None,
    base_config: str | None = None,
    variables: dict | None = None,
    overrides: dict | None = None,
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
) -> dict:
    """Execute a tradingo DAG config on the Celery workers, inside research.<run_name>.

    Returns at once with {job_id, tasks, outputs, inputs, warnings}; follow with get_dag_run.

    run_name: your name for the research namespace (letters, digits, _ -). Jobs with the same
    name share symbols.
    config_yaml OR base_config (a file from list_strategy_configs): tradingo task config.
    Each task: {function, depends_on, symbols_in, symbols_out, params, publish_args}; stages
    and include: work. Use plain symbol names; the server adds the research prefix.
    variables: Jinja variables. data_interval_start/end default to start_date/end_date;
    production configs expect both (Airflow supplies them), so pass them when omitting dates.
    overrides: {task_name: {...}} deep-merged into tasks, e.g. {"signals.x": {"params":
    {"long_vol": 24}}}. null removes a key.
    tasks: run only these (default: all). with_deps: true, false, or a depth (applies to tasks).
    skip_deps: regex of dependency names not to follow.
    start_date/end_date: time window given to every task (limits reads); omit for full history.
    batch_interval: e.g. "1month", "5days", "1hour"; needs both dates. batch_mode: stepped
    (all tasks interval by interval), task (each task over all intervals, then the next),
    deps-first (dependencies over the whole window, then the requested tasks interval by interval).
    force_rerun: false skips steps already done in this run with identical config and inputs.
    clean: delete each output before its first write.
    read_from_source: ["library/symbol"] inputs to read unprefixed even though the run writes them.
    validate_only: plan and report, execute nothing.
    """
    return jobs.submit(
        run_name,
        config_yaml=config_yaml,
        base_config=base_config,
        variables=variables,
        overrides=overrides,
        tasks=tasks,
        with_deps=with_deps,
        skip_deps=skip_deps,
        start_date=start_date,
        end_date=end_date,
        batch_interval=batch_interval,
        batch_mode=batch_mode,
        force_rerun=force_rerun,
        clean=clean,
        read_from_source=read_from_source,
        validate_only=validate_only,
    )


MAX_WAIT_SECONDS = 120


@_register_tool()
async def get_dag_run(
    job_id: str, wait_seconds: int = 0, include_steps: bool = False
) -> dict:
    """Status of a submitted DAG run: running | success | failed | stopped | interrupted,
    with step counts per task, running steps, and errors with worker tracebacks.

    wait_seconds (max 120): wait for the job to finish before answering.
    include_steps: list every (task, window) step.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + min(max(wait_seconds, 0), MAX_WAIT_SECONDS)
    with span("mcp.tool get_dag_run", **{"rpc.system": "mcp"}):
        while jobs.is_active(job_id) and loop.time() < deadline:
            await asyncio.sleep(0.5)
        result: dict = _capped(jobs.get)(job_id, include_steps=include_steps)
    return result


@mcp.tool()
@_capped
def list_dag_runs(run_name: str | None = None, limit: int = 20) -> list[dict]:
    """Submitted DAG runs, newest first."""
    return jobs.list_jobs(run_name=run_name, limit=limit)


@mcp.tool()
@_capped
def stop_dag_run(job_id: str) -> dict:
    """Revoke a DAG run's in-flight tasks and dispatch nothing further."""
    return jobs.stop(job_id)


@mcp.tool()
@_capped
def list_run_symbols(run_name: str, regex: str = "") -> dict:
    """Every (library, symbol) a research run has written, with the job and task that
    declared it, plus declared outputs that don't exist (yet)."""
    return jobs.list_run_symbols(run_name, regex=regex)


@mcp.tool()
@_capped
def read_run_symbol(
    run_name: str,
    library: str,
    symbol: str,
    start: str | None = None,
    end: str | None = None,
    columns: list[str] | None = None,
    tail: int = 100,
) -> dict:
    """Last `tail` rows of a run's symbol; `symbol` with or without the research prefix."""
    return jobs.read_run_symbol(
        run_name, library, symbol, start=start, end=end, columns=columns, tail=tail
    )


@mcp.tool()
@_capped
def delete_run(run_name: str) -> dict:
    """Delete all symbols under research.<run_name>. and the run's job records."""
    return jobs.delete_run(run_name)


@mcp.tool()
@_capped
def list_strategy_configs() -> list[str]:
    """Strategy configs and resource files usable as base_config / include."""
    return run_space.list_strategy_configs()


@mcp.tool()
@_capped
def read_strategy_config(name: str) -> str:
    """The unrendered text of a strategy config or resource file."""
    return run_space.read_strategy_config(name)


# ---------------------------------------------------------------------------
# results tools
# ---------------------------------------------------------------------------


@mcp.tool()
@_capped
def get_metrics(run_id: str) -> dict:
    """Read backtest results and return canonical metric dict."""
    return results.get_metrics(run_id)


@mcp.tool()
@_capped
def get_portfolio_summary(run_id: str) -> str:
    """Return backtest portfolio DataFrame as JSON for plotting."""
    return results.get_portfolio_summary(run_id)


@mcp.tool()
@_capped
def get_instrument_pnl(run_id: str, field: str = "total_pnl") -> str:
    """Read per-instrument backtest field."""
    return results.get_instrument_pnl(run_id, field)


@mcp.tool()
@_capped
def compare(run_ids: list[str], metrics: list[str] | None = None) -> str:
    """Side-by-side markdown table of metrics across runs."""
    return results.compare(run_ids, metrics=metrics)


@mcp.tool()
@_capped
def open_in_monitor(run_id: str) -> str:
    """Return Monitor URL pre-filtered to this portfolio."""
    return results.open_in_monitor(run_id)


# ---------------------------------------------------------------------------
# research bank tools (read-only; index of every agent-research run)
# ---------------------------------------------------------------------------
# Item keys are "<run_id>/<item_id>". Graph node ids are "<type>:<value>", e.g. instrument:EURUSD,
# mechanism:event-drift, data_source:dukascopy-5min, cause:below-cost-floor, theme:<slug>, item:<key>,
# lesson:<id>. Wherever a node is expected, a bare value ("EURUSD", "below-cost-floor") also works.


@mcp.tool()
@_capped
def research_search(
    query: str = "",
    about: list[str] | None = None,
    theme: str | None = None,
    verdict: str | None = None,
    decision: str | None = None,
    since: str | None = None,
    limit: int = 20,
) -> list[dict]:
    """Full-text search over past research items (thesis, findings, reviews, tags), newest-relevant first.

    about: graph nodes every result must link to, e.g. ["instrument:EURUSD", "cause:below-cost-floor"].
    verdict: promising | no-edge | inconclusive. decision: promote | kill | continue. since: YYYY-MM-DD.
    Empty query lists items matching the filters, newest first.
    """
    return research_bank.search(
        query,
        about=about,
        theme=theme,
        verdict=verdict,
        decision=decision,
        since=since,
        limit=limit,
    )


@mcp.tool()
@_capped
def research_similar(
    thesis: str, limit: int = 10, exclude: str | None = None
) -> list[dict]:
    """Past items most similar to a thesis (BM25 over thesis/findings/review/tags). Use before proposing
    or testing an idea; ``exclude`` drops one item key (e.g. the item being researched).
    """
    return research_bank.similar(thesis, limit=limit, exclude=exclude)


@mcp.tool()
@_capped
def research_item(
    key: str, include_findings: bool = True, max_chars: int = 20000
) -> dict:
    """One item: catalog row (normalised metrics, tags, decision, DSR), findings.md text and every graph link
    in and out. ``key`` is "<run_id>/<item_id>" or a unique item_id."""
    return research_bank.get_item(
        key, include_findings=include_findings, max_chars=max_chars
    )


@mcp.tool()
@_capped
def research_lessons(
    query: str = "",
    about: list[str] | None = None,
    type: str | None = None,
    status: str = "active",
    limit: int = 50,
) -> list[dict]:
    """Lessons ledger: generalised findings with evidence. type: market | data | method | tooling.
    about: nodes the lesson concerns (directly, or via its evidence items), e.g. ["data_source:dukascopy-5min"].
    status: active | superseded | retired | any."""
    return research_bank.lessons(
        query, about=about, type=type, status=status, limit=limit
    )


@mcp.tool()
@_capped
def research_neighbours(
    node: str,
    edge_types: list[str] | None = None,
    direction: str = "both",
    depth: int = 1,
    limit: int = 200,
) -> dict:
    """Walk the research knowledge graph from a node (depth 1-3). Edge types: in_run, in_theme, tests, uses,
    continued_from, killed_because, variant_of, related_to, contradicts, supported_by, contradicted_by,
    supersedes, about, pnl_corr. E.g. node="cause:below-cost-floor", direction="in" lists every item killed
    by costs; node="instrument:XAUUSD", depth=2 shows what was tested on gold and what it connects to.
    """
    return research_bank.neighbours(
        node, edge_types=edge_types, direction=direction, depth=depth, limit=limit
    )


@mcp.tool()
@_capped
def research_lineage(key: str) -> dict:
    """Continuation chain of an item (ancestors -> item -> descendants) plus variant/related/contradicting
    items and PnL-correlated items."""
    return research_bank.lineage(key)


@mcp.tool()
@_capped
def research_theme(slug: str | None = None) -> dict | list[dict]:
    """A theme's stats (items, trial count, null-max Sharpe a new variant must beat), its items, lessons and
    the latest state-of-the-theme note. No slug lists all themes."""
    return research_bank.theme(slug)


@mcp.tool()
@_capped
def research_untested(target: str, dimension: str = "mechanism") -> dict:
    """Gaps: taxonomy values of ``dimension`` (mechanism | trigger | horizon | asset_class | data_source |
    method) never tested on items linked to ``target`` (e.g. "EURUSD", "asset_class:commodity").
    """
    return research_bank.untested(target, dimension=dimension)


@mcp.tool()
@_capped
def research_contradictions() -> dict:
    """Lessons that contradict each other, lessons with counter-evidence, and items that contradict items."""
    return research_bank.contradictions()


# ---------------------------------------------------------------------------
# news tools
# ---------------------------------------------------------------------------


@mcp.tool()
@_capped
def fetch_news(query: str, lookback_days: int = 7, limit: int = 20) -> list[dict]:
    """Search Miniflux entries matching query, published within lookback_days."""
    return news.fetch(query, lookback_days=lookback_days, limit=limit)


@mcp.tool()
@_capped
def list_feeds() -> list[dict]:
    """List all RSS feeds configured in Miniflux."""
    return news.list_feeds()


@mcp.tool()
@_capped
def add_feed(feed_url: str, category_id: int | None = None) -> dict:
    """Add a new RSS feed to Miniflux."""
    return news.add_feed(feed_url, category_id=category_id)


@mcp.tool()
@_capped
def remove_feed(feed_id: int) -> dict:
    """Remove a feed from Miniflux by ID."""
    return news.remove_feed(feed_id)


@mcp.tool()
@_capped
def refresh_feeds(feed_id: int | None = None) -> dict:
    """Trigger a Miniflux feed refresh. Refreshes all feeds if feed_id is omitted."""
    return news.refresh_feeds(feed_id=feed_id)


@mcp.tool()
@_capped
def economic_calendar(
    lookback_days: int = 3,
    lookahead_days: int = 7,
    currencies: list[str] | None = None,
) -> list[dict]:
    """Fetch economic calendar events."""
    return news.calendar(
        lookback_days=lookback_days,
        lookahead_days=lookahead_days,
        currencies=currencies,
    )


# ---------------------------------------------------------------------------
# risk tools
# ---------------------------------------------------------------------------


@mcp.tool()
@_capped
def vol_target_size(
    universe: str,
    capital: float,
    annual_vol_target: float = 0.20,
    halflife: int = 36,
    lookback_days: int = 120,
) -> dict:
    """Compute per-instrument notional based on vol targeting."""
    return risk.vol_target_size(
        universe=universe,
        capital=capital,
        annual_vol_target=annual_vol_target,
        halflife=halflife,
        lookback_days=lookback_days,
    )


@mcp.tool()
@_capped
def live_portfolio_summary() -> dict:
    """Aggregate latest net/gross exposure across live portfolios."""
    return risk.portfolio_summary()


# ---------------------------------------------------------------------------
# notification tools
# ---------------------------------------------------------------------------


@mcp.tool()
def send_email(subject: str, body: str, attachments: list[str] | None = None) -> dict:
    """Send an email to the configured recipients (TP_MCP_EMAIL_RECIPIENTS, semicolon-separated).

    body is HTML. attachments is an optional list of file paths (e.g. figures,
    reports) to attach; missing paths are silently skipped.
    """
    return notifications.send_email(subject=subject, body=body, attachments=attachments)


# ---------------------------------------------------------------------------
# python exec tool
# ---------------------------------------------------------------------------


@mcp.tool()
def run_python(code: str, timeout: int = 60) -> dict:
    """Execute an arbitrary Python snippet and return its output.

    The snippet runs in a namespace that already has:
      - ``pd``           (pandas)
      - ``np``           (numpy)
      - ``arctic_client`` (factory → configured ArcticDB instance)

    Use ``print()`` to produce visible output; the return value of the last
    expression is NOT captured automatically — assign it and print it.

    Returns a dict with keys:
      ``stdout``  – everything written to stdout
      ``stderr``  – everything written to stderr
      ``error``   – traceback string (only present on exception or timeout)

    Example:
        code = '''
        ac = arctic_client()
        lib = ac.get_library("prices")
        print(lib.list_symbols()[:5])
        '''
    """
    return exec_python.run_script(code, timeout=timeout)


# ---------------------------------------------------------------------------
# literature catalogue tools (read-only; research-catalog, needs RC_DB_URL with the reader role)
# ---------------------------------------------------------------------------


@mcp.tool()
@_capped
def literature_search(
    query: str = "",
    mechanism: list[str] | None = None,
    asset_class: list[str] | None = None,
    method: list[str] | None = None,
    horizon: list[str] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    full_text_only: bool = False,
    limit: int = 10,
) -> dict:
    """Search the systematic-investing literature catalogue (academic papers, not past Tradingo research).

    query: free text; supports "quoted phrases" and -excluded terms. Empty lists papers matching the
    filters, newest first.
    mechanism / asset_class / method / horizon: filters. Catalogue values (e.g. time_series_momentum,
    commodities, daily) and research-bank values (e.g. momentum, commodity) both work; an unknown value
    returns the valid list. date_from / date_to: YYYY-MM-DD.
    Only relevant and borderline papers are searched. Returns total plus compact hits; use
    literature_paper(id) for the abstract, locations and documents.
    """
    return literature.literature_search(
        query,
        mechanism=mechanism,
        asset_class=asset_class,
        method=method,
        horizon=horizon,
        date_from=date_from,
        date_to=date_to,
        full_text_only=full_text_only,
        limit=limit,
    )


@mcp.tool()
@_capped
def literature_paper(ref: str) -> dict:
    """Full record for one paper: abstract, facets, locations, archived documents.

    ref: the id from a search result, ``doi:10.…``, ``arxiv:2401.01234`` or an OpenAlex id. A paper
    merged into another resolves to the surviving record (see merged_from).
    """
    return literature.literature_paper(ref)


@mcp.tool()
@_capped
def literature_read(
    ref: str, section: str | None = None, max_chars: int = 20000
) -> dict:
    """Read a paper's full text (the current parse), whole or one section.

    ref: as for literature_paper. section: a section id or title fragment such as "results"
    or "data" (case-insensitive; subsections are included); omit it for the abstract and
    every section. The result lists every section (id, title, size) so you can follow up with
    a narrower read. Text is cut at max_chars (``truncated`` says whether it was); ask for a
    section to read further into a long paper. A paper without parsed text returns an error.
    """
    return literature.literature_read(ref, section=section, max_chars=max_chars)


@mcp.tool()
@_capped
def literature_studies(
    mechanism: list[str] | None = None,
    asset_class: list[str] | None = None,
    data_frequency: list[str] | None = None,
    holding_days_min: int | None = None,
    holding_days_max: int | None = None,
    sample_start_before: str | None = None,
    out_of_sample: bool | None = None,
    sort: str = "reported_sharpe",
    limit: int = 50,
) -> dict:
    """Compare what papers report: one row per extracted strategy study.

    Use for questions like "compare reported Sharpe and cost assumptions across commodity
    trend-following papers": mechanism=["time_series_momentum"], asset_class=["commodities"].
    Filters take catalogue or research-bank vocabulary values (an unknown value returns the
    valid list). data_frequency: tick, intraday, daily, weekly, monthly, quarterly, annual.
    holding_days_min / holding_days_max: some holding period in trading days within the bound.
    sample_start_before: YYYY-MM-DD. out_of_sample: true for held-out or live results only.
    sort: reported_sharpe (default, best first), cost_assumption_bp, sample_start or year.
    Figures are machine-extracted from the paper text and each is backed by a quote:
    literature_paper(paper_id) shows the quotes, literature_read the context. Missing keys
    mean the paper did not state the value. sharpe_is_net says whether costs were deducted.
    """
    return literature.literature_studies(
        mechanism=mechanism,
        asset_class=asset_class,
        data_frequency=data_frequency,
        holding_days_min=holding_days_min,
        holding_days_max=holding_days_max,
        sample_start_before=sample_start_before,
        out_of_sample=out_of_sample,
        sort=sort,
        limit=limit,
    )


@mcp.tool()
@_capped
def literature_stats() -> dict:
    """Literature catalogue size by relevance, archived documents, pipeline backlog, last discovery."""
    return literature.literature_stats()


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
