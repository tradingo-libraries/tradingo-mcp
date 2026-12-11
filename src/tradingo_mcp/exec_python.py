"""Execute arbitrary Python snippets and capture their output."""

from __future__ import annotations

import contextlib
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import threading
import traceback
from typing import Any

# Each snippet is a separate interpreter holding pandas and ArcticDB; bound them so
# concurrent calls can't exhaust the server container's memory.
_SLOTS = threading.BoundedSemaphore(2)


def _exec_in_namespace(code: str) -> dict[str, str]:
    import numpy as np
    import pandas as pd

    from tradingo_mcp.arctic import arctic_client

    namespace: dict[str, Any] = {
        "pd": pd,
        "np": np,
        "arctic_client": arctic_client,
    }

    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()

    try:
        with (
            contextlib.redirect_stdout(stdout_buf),
            contextlib.redirect_stderr(stderr_buf),
        ):
            exec(code, namespace)  # noqa: S102
        return {
            "stdout": stdout_buf.getvalue(),
            "stderr": stderr_buf.getvalue(),
        }
    except Exception:
        return {
            "stdout": stdout_buf.getvalue(),
            "stderr": stderr_buf.getvalue(),
            "error": traceback.format_exc(),
        }


def run_script(code: str, timeout: int = 60) -> dict[str, str]:
    """Execute *code* in a fresh Python process, killed after *timeout* seconds.

    A process rather than a thread: a thread cannot be stopped, so a runaway
    snippet would keep running (and the caller waiting) long after the timeout.

    The namespace pre-imports: ``pd`` (pandas), ``np`` (numpy),
    ``arctic_client`` (factory for the configured ArcticDB instance).

    Returns a dict with keys ``stdout``, ``stderr``, and optionally
    ``error`` (traceback string on exception or ``timeout``).
    """
    with _SLOTS, tempfile.TemporaryDirectory() as tmp:
        code_file = pathlib.Path(tmp) / "code.py"
        result_file = pathlib.Path(tmp) / "result.json"
        code_file.write_text(code)
        try:
            # The result comes back in a file: no pipe for a grandchild to hold open.
            proc = subprocess.run(  # noqa: S603
                [sys.executable, "-m", __spec__.name, code_file, result_file],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return _failure(f"Script timed out after {timeout}s")
        if not result_file.exists():
            return _failure(f"Script process died (exit code {proc.returncode})")
        result: dict[str, str] = json.loads(result_file.read_text())
        return result


def _failure(error: str) -> dict[str, str]:
    return {"stdout": "", "stderr": "", "error": error}


def _main(code_file: str, result_file: str) -> None:
    result = _exec_in_namespace(pathlib.Path(code_file).read_text())
    pathlib.Path(result_file).write_text(json.dumps(result))


if __name__ == "__main__":
    _main(*sys.argv[1:])
