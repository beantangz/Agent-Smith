import json
from pathlib import Path

import pytest

from agent_smith.sandbox.config import (
    SandboxConfigError,
    load_sandbox_config,
)


def test_load_sandbox_config(
    tmp_path: Path,
) -> None:
    config_file = tmp_path / "sandbox.json"

    config_file.write_text(
        json.dumps(
            {
                "authorized_imports": ["math"],
                "allowed_directories": [
                    str(tmp_path)
                ],
                "max_execution_time_seconds": 5,
                "max_memory_mb": 256,
            }
        ),
        encoding="utf-8",
    )

    config = load_sandbox_config(config_file)

    assert config.authorized_imports == ["math"]
    assert config.allowed_directories == [
        str(tmp_path)
    ]
    assert config.max_execution_time_seconds == 5
    assert config.max_memory_mb == 256


def test_reject_invalid_sandbox_config(
    tmp_path: Path,
) -> None:
    config_file = tmp_path / "invalid.json"

    config_file.write_text(
        json.dumps(
            {
                "max_execution_time_seconds": -1,
                "max_memory_mb": 0,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        SandboxConfigError,
        match="Invalid sandbox configuration",
    ):
        load_sandbox_config(config_file)


def test_reject_missing_sandbox_config(
    tmp_path: Path,
) -> None:
    missing_file = tmp_path / "missing.json"

    with pytest.raises(
        SandboxConfigError,
        match="Cannot read sandbox configuration",
    ):
        load_sandbox_config(missing_file)