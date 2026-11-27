from pathlib import Path

import pytest

from agent_smith.sandbox.config import SandboxConfig
from agent_smith.sandbox.executor import Sandbox


def create_config(
    allowed_directory: Path,
    authorized_imports: list[str] | None = None,
) -> SandboxConfig:
    """Create a small sandbox configuration for security tests."""

    imports = (
        ["math"]
        if authorized_imports is None
        else authorized_imports
    )

    return SandboxConfig(
        authorized_imports=imports,
        allowed_directories=[str(allowed_directory)],
        max_execution_time_seconds=2.0,
        max_memory_mb=512,
    )

@pytest.mark.asyncio
async def test_sandbox_allows_authorized_import(
    tmp_path: Path,
) -> None:
    sandbox = Sandbox(
        config=create_config(tmp_path)
    )

    result = await sandbox.execute(
        """
import math
print(math.sqrt(16))
"""
    )

    assert result.error is None
    assert result.stdout.strip() == "4.0"


@pytest.mark.asyncio
async def test_sandbox_rejects_unauthorized_import(
    tmp_path: Path,
) -> None:
    sandbox = Sandbox(
        config=create_config(tmp_path)
    )

    result = await sandbox.execute(
        """
import os
"""
    )

    assert result.error is not None
    assert "ImportError" in result.error
    assert "not allowed" in result.error


@pytest.mark.asyncio
async def test_sandbox_allows_file_in_allowed_directory(
    tmp_path: Path,
) -> None:
    sandbox = Sandbox(
        config=create_config(tmp_path)
    )

    output_file = tmp_path / "allowed.txt"

    result = await sandbox.execute(
        f"""
with open({str(output_file)!r}, "w") as file:
    file.write("sandbox test")
"""
    )

    assert result.error is None
    assert output_file.read_text() == "sandbox test"


@pytest.mark.asyncio
async def test_sandbox_rejects_file_outside_allowed_directory(
    tmp_path: Path,
) -> None:
    sandbox = Sandbox(
        config=create_config(tmp_path)
    )

    result = await sandbox.execute(
        """
with open("/etc/passwd", "r") as file:
    content = file.read()
"""
    )

    assert result.error is not None
    assert "PermissionError" in result.error
    assert "is not allowed" in result.error


@pytest.mark.asyncio
async def test_sandbox_rejects_path_traversal(
    tmp_path: Path,
) -> None:
    allowed_directory = tmp_path / "allowed"
    allowed_directory.mkdir()

    sandbox = Sandbox(
        config=create_config(allowed_directory)
    )

    forbidden_path = (
        allowed_directory
        / ".."
        / "forbidden.txt"
    )

    result = await sandbox.execute(
        f"""
with open({str(forbidden_path)!r}, "w") as file:
    file.write("forbidden")
"""
    )

    assert result.error is not None
    assert "PermissionError" in result.error
    assert not (tmp_path / "forbidden.txt").exists()


@pytest.mark.asyncio
async def test_sandbox_rejects_network_module(
    tmp_path: Path,
) -> None:
    sandbox = Sandbox(
        config=create_config(
            allowed_directory=tmp_path,
            authorized_imports=["socket"],
        )
    )

    result = await sandbox.execute(
        """
import socket
"""
    )

    assert result.error is not None
    assert "ImportError" in result.error
    assert "Network module" in result.error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "dangerous_code",
    [
        'eval("2 + 2")',
        'exec("value = 42")',
        'compile("2 + 2", "", "eval")',
        'globals()',
        'locals()',
        'vars()',
    ],
)
async def test_sandbox_rejects_dangerous_builtins(
    tmp_path: Path,
    dangerous_code: str,
) -> None:
    sandbox = Sandbox(
        config=create_config(tmp_path)
    )

    result = await sandbox.execute(dangerous_code)

    assert result.error is not None
    assert "NameError" in result.error
    assert "is not defined" in result.error