"""MCP server for an existing isolated SWE-bench container."""

import argparse
import json
import os
from pathlib import Path

from mcp.server import MCPServer

from agent_smith.swebench_docker import TESTBED, DockerError, exec_in_container
from agent_smith.task_loader import load_swebench_task


mcp = MCPServer("swebench-tools")
WORKSPACE_SOURCE = (
    Path(__file__).resolve().parent / "src/agent_smith/swebench_workspace.py"
).read_text(encoding="utf-8")
MAX_OBSERVATION = 24_000


def _execute(*args: str, stdin: str | None = None, seconds: int = 60):
    container = os.environ.get("SWEBENCH_CONTAINER")
    if not container:
        raise DockerError("SWEBENCH_CONTAINER must identify the task container")
    return exec_in_container(container, *args, stdin=stdin, seconds=seconds)


def _checked_output(result) -> str:
    if result.returncode:
        raise DockerError(result.stderr.strip() or f"Container command exited {result.returncode}")
    # The workspace helper prints one extra newline.
    return result.stdout.removesuffix("\n")


def _workspace(operation: str, **arguments: object) -> str:
    payload = json.dumps({"operation": operation, "arguments": arguments})
    output = _checked_output(_execute("python3", "-c", WORKSPACE_SOURCE, stdin=payload))
    if len(output) > MAX_OBSERVATION:
        return output[:MAX_OBSERVATION] + "\n[Output truncated. Narrow the query.]"
    return output


@mcp.tool()
def read_file(filepath: str, start_line: int = 1, end_line: int | None = None) -> str:
    """Read an inclusive 1-based line range from a repository file."""
    return _workspace("read_file", filepath=filepath, start_line=start_line, end_line=end_line)


@mcp.tool()
def edit_file(filepath: str, old_str: str, new_str: str) -> str:
    """Replace one exact occurrence of old_str with new_str in an existing file."""
    return _workspace("edit_file", filepath=filepath, old_str=old_str, new_str=new_str)


@mcp.tool()
def list_files(directory: str = ".", pattern: str = "*") -> str:
    """List repository files whose relative paths match the glob pattern."""
    return _workspace("list_files", directory=directory, pattern=pattern)


@mcp.tool()
def search_code(pattern: str, file_pattern: str = "*") -> str:
    """Search repository text with a Python regular expression and a filename glob."""
    return _workspace("search_code", pattern=pattern, file_pattern=file_pattern)


@mcp.tool()
def search_function_or_class_definition_in_code(name: str) -> str:
    """Find Python function and class definitions with this exact name."""
    return _workspace("search_function_or_class_definition_in_code", name=name)


@mcp.tool()
def find_references(name: str, filepath: str, line: int) -> str:
    """Find textual Python references to a name, excluding its supplied location."""
    return _workspace("find_references", name=name, filepath=filepath, line=line)


def _command_result(result) -> str:
    def tail(value: str) -> str:
        if len(value) <= MAX_OBSERVATION:
            return value
        return "[Earlier output truncated]\n" + value[-MAX_OBSERVATION:]

    return json.dumps({
        "stdout": tail(result.stdout),
        "stderr": tail(result.stderr),
        "exit_code": result.returncode,
    })


@mcp.tool()
def run_tests() -> str:
    """Run the evaluation script supplied with the current SWE-bench task."""
    task_path = os.environ.get("SWEBENCH_TASK_FILE")
    if not task_path:
        raise ValueError("SWEBENCH_TASK_FILE must identify the task JSON")
    task = load_swebench_task(task_path)
    return _command_result(_execute("bash", "-s", stdin=task.eval_script, seconds=180))


@mcp.tool()
def get_patch() -> str:
    """Return the complete git diff of repository changes relative to HEAD."""
    _checked_output(_execute("git", "add", "--intent-to-add", "--", "."))
    result = _execute("git", "-c", "core.fileMode=false", "diff", "--no-ext-diff", "--binary", "HEAD", "--")
    if result.returncode:
        raise DockerError(result.stderr.strip() or "Could not read the repository diff")
    return result.stdout


@mcp.tool()
def run_command(command: str, workdir: str = TESTBED) -> str:
    """Run a shell command inside the task container and return stdout, stderr and exit_code."""
    prepare = (
        'cd -- "$1" || exit $?; '
        'case "$(pwd -P)" in /testbed|/testbed/*) ;; *) exit 2;; esac; '
        'exec bash -c "$2"'
    )
    return _command_result(_execute("bash", "-c", prepare, "bash", workdir, command))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.run(
            transport="streamable-http", host=args.host, port=args.port,
            streamable_http_path="/mcp",
        )


if __name__ == "__main__":
    main()
