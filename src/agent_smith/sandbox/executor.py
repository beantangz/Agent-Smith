import asyncio
import io
import multiprocessing
import json
import keyword
import signal
import math
import resource
from contextlib import redirect_stderr, redirect_stdout
from typing import Any, Optional
from multiprocessing.connection import Connection

from agent_smith.sandbox.config import SandboxConfig

from pydantic import BaseModel

from agent_smith.mcp_client import (BaseMCPClient, MCPClientError,)

from agent_smith.sandbox.security import (
    block_network_access,
    create_restricted_builtins,
)


class SandboxResult(BaseModel):
    """Result of one sandbox execution."""

    stdout: str = ""
    stderr: str = ""
    error: Optional[str] = None #Optional[str] -> peut etre str ou None
    final_answer: Optional[str] = None
    tool_output: Optional[str] = None
    timed_out: bool = False


class FinalAnswerSignal(Exception):
    """Internal signal used to stop sandbox execution."""



def _send(connection: Connection, message: dict[str, Any]) -> None:
    connection.send_bytes(json.dumps(message).encode("utf-8"))


def _receive(connection: Connection) -> dict[str, Any]:
    return json.loads(connection.recv_bytes())


def _execute_in_child(
    connection: Connection,
    config: SandboxConfig,
    tool_parameters: dict[str, list[str]],
) -> None:
    """Execute successive entries in one restricted namespace."""

    memory_limit = config.max_memory_mb * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (memory_limit, memory_limit))
    _, cpu_hard_limit = resource.getrlimit(resource.RLIMIT_CPU)
    block_network_access()
    restricted_builtins = create_restricted_builtins(
        authorized_imports=config.authorized_imports,
        allowed_directories=config.allowed_directories,
    )

    final_value: str | None = None
    last_tool_output: str | None = None

    def final_answer(answer: str) -> None:
        nonlocal final_value
        if not isinstance(answer, str):
            raise TypeError("final_answer() expects a string")
        final_value = answer
        raise FinalAnswerSignal

    def call_mcp_tool(name: str, /, **arguments: Any) -> str:
        nonlocal last_tool_output
        if name not in tool_parameters:
            raise ValueError(f"Unknown MCP tool: {name}")
        _send(connection, {"tool": name, "arguments": arguments})
        response = _receive(connection)
        if response["error"] is not None:
            raise RuntimeError(response["error"])
        last_tool_output = response["result"]
        return last_tool_output

    def wrap_tool(name: str, parameters: list[str]):
        def tool(*args: Any, **kwargs: Any) -> str:
            if len(args) > len(parameters):
                raise TypeError(f"{name}() accepts at most {len(parameters)} positional arguments")
            arguments = dict(zip(parameters, args))
            duplicates = arguments.keys() & kwargs.keys()
            if duplicates:
                raise TypeError(f"{name}() received duplicate arguments: {sorted(duplicates)}")
            return call_mcp_tool(name, **arguments, **kwargs)

        return tool

    namespace = {
        "__builtins__": restricted_builtins,
        "__name__": "__sandbox__",
        "final_answer": final_answer,
        "call_mcp_tool": call_mcp_tool,
    }
    for name, parameters in tool_parameters.items():
        if name.isidentifier() and not keyword.iskeyword(name) and name not in namespace:
            namespace[name] = wrap_tool(name, parameters)

    with connection:
        while True:
            try:
                code = _receive(connection)["code"]
            except EOFError:
                return

            usage = resource.getrusage(resource.RUSAGE_SELF)
            cpu_limit = math.ceil(
                usage.ru_utime + usage.ru_stime + config.max_execution_time_seconds
            )
            if cpu_hard_limit != resource.RLIM_INFINITY:
                cpu_limit = min(cpu_limit, cpu_hard_limit)
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_hard_limit))

            stdout = io.StringIO()
            stderr = io.StringIO()
            final_value = None
            last_tool_output = None
            error_message = None

            try:
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    exec(code, namespace, namespace)
            except FinalAnswerSignal:
                pass
            except KeyboardInterrupt:
                _send(connection, {"interrupt": "keyboard"})
                return
            except SystemExit as error:
                exit_code = error.code
                if exit_code is not None and not isinstance(exit_code, (int, str)):
                    exit_code = str(exit_code)
                _send(connection, {"interrupt": "exit", "exit_code": exit_code})
                return
            except MemoryError:
                error_message = f"Memory limit exceeded: {config.max_memory_mb} MB"
            except Exception as error:
                error_message = f"{type(error).__name__}: {error}"

            _send(connection, {
                "stdout": stdout.getvalue(),
                "stderr": stderr.getvalue(),
                "error": error_message,
                "final_answer": final_value,
                "tool_output": last_tool_output,
            })


class Sandbox:
    """Execute Python code in a separate process."""

    def __init__(
        self,
        mcp_client: BaseMCPClient | None = None,
        config: SandboxConfig | None = None,
        *,
        persistent: bool = False,
    ) -> None:
        self.mcp_client = mcp_client
        self.config = config or SandboxConfig()
        self.persistent = persistent
        self._worker: tuple[Any, Connection] | None = None
        self._tool_parameters: dict[str, list[str]] = {}
        self._lock = asyncio.Lock()

    async def build_tools_manual(self) -> str:
        if self.mcp_client is None:
            return ""
        return await self.mcp_client.build_tools_manual()

    async def _start_worker(self) -> tuple[Any, Connection]:
        tools = await self.mcp_client.list_tools() if self.mcp_client else []
        self._tool_parameters = {
            tool.name: list(tool.input_schema.get("properties", {}))
            for tool in tools
        }
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        process = context.Process(
            target=_execute_in_child,
            args=(child, self.config, self._tool_parameters),
        )
        try:
            process.start()
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self._worker = process, parent
        return self._worker

    def close(self) -> None:
        """Release the worker and its pipe."""
        if self._worker is None:
            return
        process, connection = self._worker
        self._worker = None
        connection.close()
        process.join(timeout=0.05)
        if process.is_alive():
            process.terminate()
            process.join(timeout=0.1)
        if process.is_alive():
            process.kill()
            process.join()
        process.close()

    async def _read_result(self, process, connection: Connection) -> dict[str, Any]:
        while True:
            if not connection.poll():
                if process.is_alive():
                    await asyncio.sleep(0.01)
                    continue
                if not connection.poll():
                    break

            try:
                message = _receive(connection)
            except (EOFError, ConnectionResetError):
                break

            if "tool" in message:
                name = message["tool"]
                try:
                    if self.mcp_client is None or name not in self._tool_parameters:
                        raise MCPClientError(f"Unknown MCP tool: {name}")
                    result = await self.mcp_client.call_tool(name, message["arguments"])
                    _send(connection, {"result": result, "error": None})
                except MCPClientError as error:
                    _send(connection, {"result": "", "error": str(error)})
                continue

            return message

        if process.exitcode == -signal.SIGXCPU:
            raise asyncio.TimeoutError
        self.close()
        return {"error": "Sandbox process ended without returning a result"}

    async def execute(self, code: str) -> SandboxResult:
        async with self._lock:
            try:
                process, connection = self._worker or await self._start_worker()
                _send(connection, {"code": code})
                # Keep control-flow exceptions in the calling task.
                message = await asyncio.wait_for(
                    self._read_result(process, connection),
                    timeout=self.config.max_execution_time_seconds,
                )
                if message.get("interrupt") == "keyboard":
                    raise KeyboardInterrupt
                if message.get("interrupt") == "exit":
                    raise SystemExit(message["exit_code"])
                return SandboxResult(**message)
            except asyncio.TimeoutError:
                self.close()
                return SandboxResult(
                    error=(
                        "Execution timed out after "
                        f"{self.config.max_execution_time_seconds} seconds"
                    ),
                    timed_out=True,
                )
            except BaseException:
                self.close()
                raise
            finally:
                if not self.persistent:
                    self.close()
