"""Turn an agent's tradingo config into a DAG that lives in its own research namespace.

The agent writes ordinary tradingo config, with the symbol names production uses. This module

* renders it (Jinja variables and ``include:``), applying per-task overrides,
* prefixes every output with ``research.<run_name>.``, and
* points each input at the run's copy of a symbol when the run produces it, and at the
  original symbol otherwise.
"""

from __future__ import annotations

import os
import pathlib
import re
from collections.abc import Collection, Iterator
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import yaml

from tradingo_mcp.arctic import RESEARCH_PREFIX

# No dots: "research.<run_name>." must never be a prefix of another run's symbols.
_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_CONFIG_SUFFIXES = (".yaml", ".yml", ".csv")
MAX_CONFIG_READ_BYTES = 256 * 1024

SymbolKey = tuple[str, str]  # (library, symbol)


def check_run_name(run_name: str) -> str:
    if not _RUN_NAME_RE.match(run_name):
        raise ValueError(
            f"run_name '{run_name}' must be 1-64 letters, digits, '_' or '-' (no dots)"
        )
    return run_name


def run_prefix(run_name: str) -> str:
    return f"{RESEARCH_PREFIX}{check_run_name(run_name)}."


# ---------------------------------------------------------------------------
# Strategy configs
# ---------------------------------------------------------------------------


def config_home() -> pathlib.Path:
    return pathlib.Path(
        os.environ.get("TP_CONFIG_HOME", "/opt/airflow/config/tradingo")
    )


def _config_file(name: str) -> pathlib.Path:
    home = config_home().resolve()
    path = (home / name).resolve()
    if not path.is_relative_to(home) or path.suffix not in _CONFIG_SUFFIXES:
        raise ValueError(
            f"'{name}' must be a {'/'.join(_CONFIG_SUFFIXES)} file under the config home"
        )
    if not path.is_file():
        raise FileNotFoundError(f"No config '{name}' (see list_strategy_configs)")
    return path


def list_strategy_configs() -> list[str]:
    home = config_home()
    return sorted(
        str(p.relative_to(home))
        for p in home.rglob("*")
        if p.suffix in _CONFIG_SUFFIXES and p.is_file()
    )


def read_strategy_config(name: str) -> str:
    """The unrendered text of a config or resource file."""
    path = _config_file(name)
    if path.stat().st_size > MAX_CONFIG_READ_BYTES:
        raise ValueError(f"'{name}' is larger than {MAX_CONFIG_READ_BYTES} bytes")
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _task_entries(config: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Every task or stage in ``config``, however deeply it is grouped."""
    for name, value in config.items():
        if not isinstance(value, dict):
            continue
        if any(key in value for key in ("function", "stage", "depends_on")):
            yield name, value
        else:
            yield from _task_entries(value)


def _merge(target: dict[str, Any], overrides: dict[str, Any]) -> None:
    for key, value in overrides.items():
        if value is None:
            target.pop(key, None)
        elif isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge(target[key], value)
        else:
            target[key] = value


def render_config(
    config_yaml: str | None = None,
    base_config: str | None = None,
    variables: dict[str, Any] | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Render config text (or a file under the config home) into a config mapping."""
    import jinja2
    from jinja2.sandbox import SandboxedEnvironment
    from tradingo import templates
    from tradingo.config import process_includes

    if (config_yaml is None) == (base_config is None):
        raise ValueError("Pass exactly one of config_yaml or base_config")
    text = (
        config_yaml
        if config_yaml is not None
        else read_strategy_config(base_config or "")
    )

    all_variables: dict[str, Any] = {
        "TP_CONFIG_HOME": str(config_home()),
        "TP_TEMPLATES": os.environ.get(
            "TP_TEMPLATES", str(pathlib.Path(templates.__file__).parent)
        ),
        **(variables or {}),
    }
    # only these reach the template: never the server's environment
    env = SandboxedEnvironment(undefined=jinja2.StrictUndefined)
    try:
        rendered = env.from_string(text).render(**all_variables)
    except jinja2.UndefinedError as ex:
        raise ValueError(f"{ex.message}: pass it in `variables`") from ex
    config = yaml.safe_load(rendered)
    if not isinstance(config, dict):
        raise ValueError("config must render to a YAML mapping")
    config = process_includes(config, all_variables)

    entries = dict(_task_entries(config))
    for name, override in (overrides or {}).items():
        if name not in entries:
            raise ValueError(f"overrides: no task '{name}'. Tasks: {sorted(entries)}")
        _merge(entries[name], override)
    for entry in entries.values():
        if "function" in entry:
            entry.setdefault("depends_on", [])
            entry.setdefault("params", {})
    return config


def prune_dependencies(config: dict[str, Any]) -> list[str]:
    """Drop dependencies on tasks that aren't in ``config`` (a sub-DAG, or disabled ones)."""
    entries = dict(_task_entries(config))
    present = {name for name, task in entries.items() if task.get("enabled", True)}
    warnings = []
    for name, task in entries.items():
        if name not in present or "depends_on" not in task:
            continue
        missing = [d for d in task["depends_on"] or [] if d not in present]
        task["depends_on"] = [d for d in task["depends_on"] or [] if d in present]
        if missing:
            warnings.append(
                f"{name}: dependencies not in this config (or disabled) were ignored: "
                f"{', '.join(missing)}. Make sure their outputs already exist."
            )
    return warnings


# ---------------------------------------------------------------------------
# Namespacing
# ---------------------------------------------------------------------------


@dataclass
class Namespaced:
    """What a namespaced DAG reads and writes."""

    outputs: list[dict[str, str]] = field(default_factory=list)
    inputs: list[dict[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    reads: dict[str, set[SymbolKey]] = field(default_factory=dict)  # by DAG task
    writes: dict[str, set[SymbolKey]] = field(default_factory=dict)


def _split(entry: str) -> tuple[str, str, str]:
    """``lib/sym?query`` -> (lib, sym, "?query")."""
    base, sep, query = entry.partition("?")
    library, slash, symbol = base.partition("/")
    if not slash:
        raise ValueError(f"symbol '{entry}' must look like 'library/symbol'")
    return library, symbol, sep + query


def _fill(text: str, params: dict[str, Any]) -> str:
    """Fill ``{placeholders}`` from the task params, as the worker will."""
    try:
        return text.format(**{k: str(v) for k, v in params.items()})
    except KeyError, IndexError, ValueError:
        return text


def _namespace_outputs(task: Any, prefix: str) -> set[SymbolKey]:
    """Move ``task``'s outputs under ``prefix``; return their keys."""
    publish_args = dict(task.publish_args)
    symbol_prefix = publish_args.get("symbol_prefix", "").removeprefix(prefix)
    postfix = publish_args.get("symbol_postfix", "")
    template = publish_args.get("template")

    keys: set[SymbolKey] = set()
    symbols_out = []
    for entry in list(task.symbols_out):
        library, symbol, query = _split(entry)
        if not symbol_prefix:
            symbol = symbol.removeprefix(prefix)
        full = symbol_prefix + symbol + postfix
        if full.startswith(RESEARCH_PREFIX):
            raise ValueError(
                f"{task.name}: output '{entry}' points into another research run. "
                f"Write plain symbol names; '{prefix}' is added by the server."
            )
        symbols_out.append(f"{library}/{symbol}{query}")
        keys.add((library, _fill(prefix + full, task.task_kwargs)))
    if template and (symbol_prefix + template.partition("/")[2]).startswith(
        RESEARCH_PREFIX
    ):
        raise ValueError(f"{task.name}: template '{template}' names a research run")

    if symbols_out or template:
        publish_args["symbol_prefix"] = prefix + symbol_prefix
    task.symbols_out = symbols_out
    task.publish_args = publish_args
    return keys


def units_of(task: Any) -> list[Any]:
    """The tasks that actually run: a stage's subtasks, otherwise the task itself."""
    from tradingo.dag import Stage

    return list(task.subtasks) if isinstance(task, Stage) else [task]


def namespace_dag(
    dag: Any,
    run_name: str,
    selected: list[str],
    run_outputs: Collection[SymbolKey] = (),
    read_from_source: Collection[str] = (),
) -> Namespaced:
    """Rewrite the ``selected`` tasks of ``dag`` in place to run inside ``run_name``.

    ``run_outputs`` are symbols earlier jobs of the run write. ``read_from_source``
    lists ``library/symbol`` inputs that must be read unprefixed regardless.
    """
    prefix = run_prefix(run_name)
    out = Namespaced()
    units: list[tuple[str, Any]] = []
    for name in selected:
        units.extend((name, unit) for unit in units_of(dag[name]))

    # keys are the *prefixed* names; producers maps them to the writing subtasks
    producers: dict[SymbolKey, dict[str, str]] = {}
    for name, unit in units:
        keys = _namespace_outputs(unit, prefix)
        out.writes.setdefault(name, set()).update(keys)
        for key in keys:
            producers.setdefault(key, {})[unit.name] = name
            out.outputs.append({"library": key[0], "symbol": key[1], "task": unit.name})
        if template := unit.publish_args.get("template"):
            out.warnings.append(
                f"{unit.name}: publishes by template ({template}), so its output names "
                f"aren't known in advance. Tasks reading them must name "
                f"'{unit.publish_args['symbol_prefix']}…' themselves."
            )

    # producers anywhere in the config, to warn when one isn't selected
    unselected: dict[SymbolKey, str] = {}
    for name, task in dag.items():
        if name in selected:
            continue
        for unit in units_of(task):
            publish_args = unit.publish_args
            for entry in unit.symbols_out:
                library, symbol, _ = _split(entry)
                full = (
                    publish_args.get("symbol_prefix", "")
                    + symbol
                    + publish_args.get("symbol_postfix", "")
                )
                key = (library, _fill(prefix + full, unit.task_kwargs))
                unselected[key] = unit.name

    def ancestors(name: str, seen: set[str]) -> set[str]:
        for dep in dag[name].dependencies:
            if dep.name not in seen:
                seen.add(dep.name)
                ancestors(dep.name, seen)
        return seen

    seen_inputs: set[tuple[str, str, str]] = set()
    for name, unit in units:
        load_args = dict(unit.load_args)
        load_prefix = load_args.pop("symbol_prefix", "")
        load_postfix = load_args.pop("symbol_postfix", "")

        def rewrite(value: Any) -> Any:
            if isinstance(value, dict):
                return {k: rewrite(v) for k, v in value.items()}
            if isinstance(value, list):
                return [rewrite(v) for v in value]
            if not isinstance(value, str):
                return value
            library, symbol, query = _split(value)
            full = load_prefix + symbol + load_postfix
            mine = (library, _fill(prefix + full, unit.task_kwargs))
            wanted_source = f"{library}/{full}" in read_from_source

            if full.startswith(RESEARCH_PREFIX):
                source = "run" if full.startswith(prefix) else "other-run"
            elif not wanted_source and (
                mine in run_outputs or set(producers.get(mine, {})) - {unit.name}
            ):
                source = "run"
                full = prefix + full
            else:
                source = "original"
                if mine in unselected and not wanted_source:
                    out.warnings.append(
                        f"{unit.name}: reads the original {library}/{full}; "
                        f"'{unselected[mine]}', which writes it, is not selected."
                    )

            key = (library, _fill(full, unit.task_kwargs))
            out.reads.setdefault(name, set()).add(key)
            if source == "run":
                for writer in producers.get(key, {}).values():
                    if writer != name and writer not in ancestors(name, set()):
                        out.warnings.append(
                            f"{name}: reads {key[0]}/{key[1]} from '{writer}' but "
                            "doesn't depend on it, so may run first."
                        )
            if (unit.name, *key) not in seen_inputs:
                seen_inputs.add((unit.name, *key))
                out.inputs.append(
                    {
                        "library": key[0],
                        "symbol": key[1],
                        "task": unit.name,
                        "source": source,
                    }
                )
            return f"{library}/{full}{query}"

        unit.symbols_in = {k: rewrite(v) for k, v in unit.symbols_in.items()}
        unit.load_args = load_args

    out.warnings = list(dict.fromkeys(out.warnings))
    return out


def utc_timestamp(value: str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
