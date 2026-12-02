# tradingo-mcp

## Running jobs

`submit_dag_run(run_name, ...)` executes a tradingo DAG config on the `tradingo` Celery
queue. The config is either sent as YAML or taken from `TP_CONFIG_HOME` (`base_config`,
with `variables` and per-task `overrides`). Any function the workers can import may run.

```
submit_dag_run(
    run_name="lookback24",
    base_config="etf-momentum-rt.yaml",
    variables={"tradingEnabled": False, "ETF_TICKERS": [...], "ETF_EPICS": [...],
               "TP_INCLUDE_INSTRUMENTS": False,
               "data_interval_start": "2026-11-30", "data_interval_end": "2026-12-01"},
    overrides={"signals.etf_momentum_rt.IG_US": {"params": {"long_vol": 24}}},
    tasks=["backtest.etf_momentum_rt"],
)
get_dag_run(job_id, wait_seconds=60)
get_metrics("lookback24.etf_momentum_rt")
delete_run("lookback24")
```

* The server writes every output to `research.<run_name>.<symbol>`. An input reads the
  run's copy when the config or an earlier job of the run writes it, else the original.
* Within a job, `depends_on` orders the tasks. Across jobs the caller orders them.
* `batch_interval` / `batch_mode` slice the window; `force_rerun=false` resumes.
* The server holds the `DAGRun` and dispatches downstream steps, so run one replica. After
  a restart a running job shows `interrupted`: resubmit it with `force_rerun=false`.

| Variable | Default | Purpose |
|---|---|---|
| `TP_MCP_BLOCKED_FUNCTIONS` | `tradingo.engine.` | function prefixes refused (order execution) |
| `TP_MCP_MAX_ACTIVE_JOBS` | `20` | concurrent jobs |
| `TP_MCP_MAX_STEPS` | `5000` | steps (task x interval) per job |

The prefix applies to what a task publishes through `symbols_out` (or a publish
`template`). A function that writes to ArcticDB itself, or acts on an outside service, is
not contained by it, and the blocklist guards against accidents, not against intent.
