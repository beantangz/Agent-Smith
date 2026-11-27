# La CLI (command line interface) sert d'intermediaire entre l'utilisateur et le sandbox.
# Elle permet d'utiliser la sandbox depuis le terminal en parsant les arguments
# de la ligne de commande, en lisant le code Python à exécuter, et en affichant les résultats.
import asyncio
import codeop
import shlex
import os
from pathlib import Path
from typing import Optional
import argparse

from agent_smith.mcp_client import (
    BaseMCPClient,
    MCPClientError,
    StdioMCPClient,
    StreamableHTTPMCPClient,
)

from agent_smith.sandbox.config import (
    SandboxConfig,
    SandboxConfigError,
    load_sandbox_config,
)
from agent_smith.sandbox.executor import (
    Sandbox,
    SandboxResult,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the sandbox command-line parser."""

    parser = argparse.ArgumentParser(
        prog="sandbox",
        description=(
            "Execute Python code in the Agent Smith sandbox"
        ),
    )

    parser.add_argument(
        "config_file",
        nargs="?",
        type=Path,
        help="Optional sandbox JSON configuration file",
    )

    parser.add_argument(
        "--mcp-stdio",
        type=str,
        help=(
            "Command used to launch an MCP stdio server, "
            'for example: "python mcp_tools_mbpp.py"'
        ),
    )

    parser.add_argument(
        "--mcp-server",
        type=str,
        help="URL of a streamable HTTP MCP server",
    )

    return parser

def get_config(
    config_file: Optional[Path],
) -> SandboxConfig:
    """Load a configuration or return the defaults."""

    if config_file is None:
        return SandboxConfig()

    return load_sandbox_config(config_file)

def create_stdio_client(
    command_line: str,
) -> StdioMCPClient:
    """Create an MCP client from a shell-like command."""

    command_parts = shlex.split(command_line)

    if not command_parts:
        raise ValueError(
            "The MCP stdio command cannot be empty"
        )

    return StdioMCPClient(
        command=command_parts[0],
        args=command_parts[1:],
        env=dict(os.environ),
    )

def print_result(result: SandboxResult) -> None:
    """Print one sandbox execution result."""

    if result.stdout:
        print(result.stdout, end="")

        if not result.stdout.endswith("\n"):
            print()

    if result.stderr:
        print("stderr:")
        print(result.stderr)

    if result.error:
        print(f"error: {result.error}")

    if result.tool_output:
        print("tool output:")
        print(result.tool_output)

    if result.final_answer is not None:
        print("final answer:")
        print(result.final_answer)

    if result.timed_out:
        print("execution timed out")

def read_code() -> Optional[str]:
    """Read one complete Python block from the terminal."""

    lines: list[str] = []

    while True:
        prompt = ">>> " if not lines else "... "

        try:
            line = input(prompt)
        except EOFError:
            print()
            return None

        if not lines and line.strip() == "exit":
            return None

        lines.append(line)
        source = "\n".join(lines)

        try:
            compiled = codeop.compile_command(
                source,
                symbol="exec",
            )
        except SyntaxError:
            return source

        if compiled is not None:
            return source

async def run_repl(sandbox: Sandbox) -> None:
    """Run the interactive sandbox prompt."""

    print("Agent Smith sandbox")
    print("Type Python code or 'exit' to quit.")

    try:
        while True:
            try:
                code = read_code()
            except KeyboardInterrupt:
                print()
                continue

            if code is None:
                break

            result = await sandbox.execute(code)
            print_result(result)
            if result.timed_out:
                print("Sandbox state reset after timeout.")
    finally:
        sandbox.close()


async def async_main() -> int:
    """Run the sandbox CLI."""

    parser = build_parser()
    args = parser.parse_args()

    if args.mcp_stdio and args.mcp_server:
        parser.error(
            "--mcp-stdio and --mcp-server "
            "cannot be used together"
        )

    try:
        config = get_config(args.config_file)
    except SandboxConfigError as error:
        print(f"Configuration error: {error}")
        return 1

    if args.mcp_server:
        mcp_client = StreamableHTTPMCPClient(
            url=args.mcp_server
        )

        try:
            async with mcp_client:
                sandbox = Sandbox(
                    mcp_client=mcp_client,
                    config=config,
                    persistent=True,
                )
                await run_repl(sandbox)

        except MCPClientError as error:
            print(f"MCP error: {error}")
            return 1

        return 0

    if args.mcp_stdio:
        try:
            mcp_client = create_stdio_client(
                args.mcp_stdio
            )
        except ValueError as error:
            print(f"MCP configuration error: {error}")
            return 1

        try:
            async with mcp_client:
                sandbox = Sandbox(
                    mcp_client=mcp_client,
                    config=config,
                    persistent=True,
                )
                await run_repl(sandbox)

        except MCPClientError as error:
            print(f"MCP error: {error}")
            return 1

        return 0

    sandbox = Sandbox(config=config, persistent=True)
    await run_repl(sandbox)

    return 0


def main() -> None:
    """Synchronous entry point for the CLI."""

    try:
        exit_code = asyncio.run(async_main()) # lance la sandbox
    except KeyboardInterrupt:
        print()
        exit_code = 130

    raise SystemExit(exit_code)