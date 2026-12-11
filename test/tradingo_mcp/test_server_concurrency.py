"""A slow tool must not stop the server answering other requests."""

from __future__ import annotations

import asyncio
import time

from tradingo_mcp import server


def test_slow_sync_tool_does_not_block_the_event_loop(monkeypatch):
    def slow(code, timeout):
        time.sleep(1)
        return {"stdout": code, "stderr": ""}

    monkeypatch.setattr(server.exec_python, "run_script", slow)

    async def main():
        call = asyncio.create_task(server.mcp.call_tool("run_python", {"code": "x"}))
        ticks = 0
        while not call.done():
            await asyncio.sleep(0.05)
            ticks += 1
        await call
        return ticks

    assert asyncio.run(main()) >= 5
