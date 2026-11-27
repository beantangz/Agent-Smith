import pytest

from agent_smith.sandbox.config import SandboxConfig
from agent_smith.sandbox.executor import Sandbox


@pytest.mark.asyncio
async def test_sandbox_stops_infinite_loop() -> None:
    sandbox = Sandbox(
        config=SandboxConfig(
            max_execution_time_seconds=0.2,
            max_memory_mb=512,
        )
    )

    result = await sandbox.execute(
        """
while True:
    pass
"""
    )

    assert result.timed_out is True
    assert result.error is not None
    assert "Execution timed out" in result.error


@pytest.mark.asyncio
async def test_sandbox_enforces_memory_limit() -> None:
    sandbox = Sandbox(
        config=SandboxConfig(
            max_execution_time_seconds=5.0,
            max_memory_mb=128,
        )
    )

    result = await sandbox.execute(
        """
large_value = bytearray(256 * 1024 * 1024)
"""
    )

    assert result.timed_out is False
    assert result.error is not None
    assert "Memory limit exceeded" in result.error