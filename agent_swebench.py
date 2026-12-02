"""Run Agent Smith on a SWE-bench task JSON."""

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

from agent_smith.agent.swebench_agent import SWEBenchAgent
from agent_smith.mcp_client import MCPClientError, StdioMCPClient
from agent_smith.openai_compatible_client import OpenAICompatibleClient
from agent_smith.output_models import SolutionOutput
from agent_smith.sandbox.config import SandboxConfig
from agent_smith.sandbox.executor import Sandbox
from agent_smith.swebench_docker import DockerError, benchmark_container
from agent_smith.task_loader import TaskLoadingError, load_swebench_task
from agent_smith.task_models import SWEBenchTaskInput


TIME_LIMIT = 900
# Reserve time for a pending HTTP request and container cleanup.
RUN_BUDGET = TIME_LIMIT - 50


async def run_agent(
    args: argparse.Namespace,
    task: SWEBenchTaskInput,
    container: str,
    api_key: str,
    deadline: float,
) -> SolutionOutput:
    client = StdioMCPClient(
        command=sys.executable,
        args=[str(Path(__file__).with_name("mcp_tools_swebench.py").resolve())],
        env={
            "SWEBENCH_CONTAINER": container,
            "SWEBENCH_TASK_FILE": str(args.task_file.resolve()),
        },
    )
    async with client:
        sandbox = Sandbox(
            mcp_client=client,
            config=SandboxConfig(max_execution_time_seconds=195, allowed_directories=[]),
        )
        agent = SWEBenchAgent(
            llm_client=OpenAICompatibleClient(
                api_url=args.provider_url,
                model_name=args.model_name,
                api_key=api_key,
                timeout_seconds=30,
            ),
            sandbox=sandbox,
            max_iterations=args.max_iterations,
            timeout_seconds=max(0, deadline - time.monotonic() - 2),
        )
        return await agent.run(task)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-file", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--provider-url", required=True)
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--max-iterations", type=int, choices=range(1, 31), default=30)
    args = parser.parse_args()

    try:
        task = load_swebench_task(args.task_file)
    except TaskLoadingError as error:
        parser.error(str(error))

    started = time.monotonic()
    result: SolutionOutput | None = None
    try:
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            raise ValueError(f"Missing API key in {args.api_key_env}")
        with benchmark_container(task.docker_image, timeout=RUN_BUDGET) as container:
            async def run_with_deadline() -> SolutionOutput:
                deadline = started + RUN_BUDGET
                seconds = deadline - time.monotonic()
                if seconds <= 0:
                    raise asyncio.TimeoutError
                return await asyncio.wait_for(
                    run_agent(args, task, container, api_key, deadline), timeout=seconds
                )

            result = asyncio.run(run_with_deadline())
    except (ValueError, DockerError, MCPClientError, asyncio.TimeoutError) as error:
        detail = str(error) or "SWE-bench execution timed out"
        if result is None:
            result = SolutionOutput(
                task_id=task.instance_id,
                benchmark="swebench",
                success=False,
                solution="",
                iterations=0,
                total_requests=0,
                total_input_tokens=0,
                total_output_tokens=0,
                total_time_seconds=0,
                error=detail,
            )
        else:
            result.success = False
            result.error = (
                f"{result.error}\nContainer cleanup failed: {detail}"
                if result.error else f"Container cleanup failed: {detail}"
            )

    result.total_time_seconds = time.monotonic() - started
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    except OSError as error:
        print(f"Could not write solution: {error}", file=sys.stderr)
        return 1
    if result.error:
        print(result.error, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
