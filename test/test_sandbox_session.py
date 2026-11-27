import asyncio

import pytest
from mcp.types import Tool

from agent_smith.sandbox.config import SandboxConfig
from agent_smith.sandbox.executor import Sandbox


class ArithmeticMCPClient:
    async def list_tools(self) -> list[Tool]:
        return [
            Tool(
                name="add",
                inputSchema={
                    "type": "object",
                    "properties": {"left": {"type": "integer"}, "right": {"type": "integer"}},
                    "required": ["left", "right"],
                },
            ),
            Tool(name="read-value", inputSchema={"type": "object"}),
        ]

    async def call_tool(self, name: str, arguments: dict[str, object]) -> str:
        if name == "read-value":
            return "42"
        return str(arguments["left"] + arguments["right"])


@pytest.mark.asyncio
async def test_session_keeps_functions_and_exposes_discovered_tools() -> None:
    sandbox = Sandbox(mcp_client=ArithmeticMCPClient(), persistent=True)
    try:
        result = await sandbox.execute("def increment(x): return add(x, right=1)")
        assert result.error is None
        result = await sandbox.execute("print(increment(41), call_mcp_tool('read-value'))")
        assert result.error is None
        assert result.stdout == "42 42\n"
        assert result.tool_output == "42"
        result = await sandbox.execute("final_answer('complete')")
        assert result.final_answer == "complete"
    finally:
        sandbox.close()


@pytest.mark.asyncio
async def test_session_can_execute_again_after_timeout() -> None:
    sandbox = Sandbox(
        config=SandboxConfig(max_execution_time_seconds=1),
        persistent=True,
    )
    try:
        assert (await sandbox.execute("x = 42")).error is None
        assert (await sandbox.execute("while True: pass")).timed_out
        assert "NameError" in (await sandbox.execute("print(x)")).error
        assert (await sandbox.execute("print(42)")).stdout == "42\n"
    finally:
        sandbox.close()


@pytest.mark.asyncio
async def test_tool_wait_respects_execution_timeout() -> None:
    class SlowMCPClient(ArithmeticMCPClient):
        async def call_tool(self, name: str, arguments: dict[str, object]) -> str:
            await asyncio.sleep(60)
            return ""

    sandbox = Sandbox(
        mcp_client=SlowMCPClient(),
        config=SandboxConfig(max_execution_time_seconds=1),
    )
    assert (await sandbox.execute("add(1, 2)")).timed_out
