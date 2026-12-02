from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from agent_smith.task_models import MBPPTaskInput, SWEBenchTaskInput


class TaskLoadingError(Exception):
    """Raised when a task file cannot be loaded."""


TaskModel = TypeVar("TaskModel", bound=BaseModel)


def load_mbpp_task(filepath: str | Path) -> MBPPTaskInput:
    return _load_task(filepath, MBPPTaskInput, "MBPP")


def load_swebench_task(filepath: str | Path) -> SWEBenchTaskInput:
    return _load_task(filepath, SWEBenchTaskInput, "SWE-bench")


def _load_task(
    filepath: str | Path, model: type[TaskModel], benchmark: str
) -> TaskModel:

    path = Path(filepath)

    if not path.is_file():
        raise TaskLoadingError(
            f"Task file not found: {filepath}"
        )

    try:
        content = path.read_text(encoding="utf-8")
    except OSError as error:
        raise TaskLoadingError(
            f"Cannot read task file: {error}"
        ) from error

    try:
        return model.model_validate_json(content)
    except ValidationError as error:
        raise TaskLoadingError(
            f"Invalid {benchmark} task: {error}"
        ) from error
