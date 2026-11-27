from pathlib import Path

from pydantic import BaseModel, Field, ValidationError


class SandboxConfigError(Exception):
    """Raised when a sandbox configuration cannot be loaded."""


class SandboxConfig(BaseModel):
    """Security and resource limits for sandbox execution."""

    authorized_imports: list[str] = Field(
        default_factory=lambda: [
            "math",
            "math.*",
            "collections",
            "collections.*",
            "itertools",
            "re",
            "json",
            "typing",
            "typing.*",
            "functools",
            "operator",
            "heapq",
            "bisect",
            "copy",
            "string",
            "random",
            "datetime",
            "datetime.*",
            "array",
            "cmath",
        ]
    )

    allowed_directories: list[str] = Field(
        default_factory=lambda: [
            "/testbed",
            "/tmp/agent",
        ]
    )

    max_execution_time_seconds: float = Field(
        default=30.0,
        gt=0,
    )

    max_memory_mb: int = Field(
        default=512,
        gt=0,
    )


def load_sandbox_config(
    filepath: str | Path,
) -> SandboxConfig:
    """Load and validate a sandbox configuration from JSON."""

    path = Path(filepath)

    try:
        json_content = path.read_text(
            encoding="utf-8"
        )
    except OSError as error:
        raise SandboxConfigError(
            f"Cannot read sandbox configuration: {error}"
        ) from error

    try:
        return SandboxConfig.model_validate_json(
            json_content
        )
    except ValidationError as error:
        raise SandboxConfigError(
            f"Invalid sandbox configuration: {error}"
        ) from error