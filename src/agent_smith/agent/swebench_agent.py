"""Thought → Code → Observation loop for repository repair tasks."""

import asyncio
import time

from agent_smith.code_extractor import CodeExtractionError, extract_python_code
from agent_smith.llm_client import LLMClient
from agent_smith.mcp_client import MCPClientError
from agent_smith.openai_compatible_client import LLMClientError
from agent_smith.output_models import SolutionOutput, StepMetrics
from agent_smith.sandbox.executor import Sandbox, SandboxResult
from agent_smith.task_models import SWEBenchTaskInput


SYSTEM_PROMPT = """You are a Python coding agent repairing a repository in /testbed.
Use the supplied issue and the local repository. Stay within this benchmark
workspace. Do not contact external systems or obtain existing solutions.

For each step, return one executable Markdown Python code block. Use the
Python functions listed below. Print observations you need to see next.
Start with targeted searches and line ranges. Understand the relevant code and
tests, make a minimal fix, and use targeted tests to verify behavior. Run the
evaluation script if time permits. Preserve unrelated changes. Keep shell
operations limited to repository inspection, editing, and testing.

When ready to submit, use final_answer(get_patch()) in its own Python block.
Submit a patch produced by the repository, with no Markdown fences around
the patch itself.
"""


def format_observation(result: SandboxResult) -> str:
    return "\n".join(
        f"{label}\n{value[:24_000]}"
        for label, value in (
            ("stdout", result.stdout),
            ("stderr", result.stderr),
            ("error", result.error),
            ("tool output", result.tool_output if not result.stdout else None),
            ("final answer", "Patch submitted." if result.final_answer is not None else None),
        )
        if value
    ) or "No output."


class SWEBenchAgent:
    def __init__(
        self,
        llm_client: LLMClient,
        sandbox: Sandbox,
        *,
        max_iterations: int = 30,
        max_input_tokens: int = 300_000,
        max_output_tokens: int = 10_000,
        timeout_seconds: float = 900,
    ) -> None:
        self.llm_client = llm_client
        self.sandbox = sandbox
        self.max_iterations = max_iterations
        self.max_input_tokens = max_input_tokens
        self.max_output_tokens = max_output_tokens
        self.timeout_seconds = timeout_seconds

    async def run(self, task: SWEBenchTaskInput) -> SolutionOutput:
        started = time.monotonic()
        deadline = started + self.timeout_seconds
        system_prompt = SYSTEM_PROMPT
        user_prompt = (
            f"Instance: {task.instance_id}\nRepository: {task.repo}\n"
            f"Issue:\n{task.problem_statement}\nHints:\n{task.hints_text}"
        )
        steps: list[StepMetrics] = []
        total_requests = 0
        input_tokens = 0
        output_tokens = 0
        patch = ""
        error: str | None = None

        def remaining() -> float:
            seconds = deadline - time.monotonic()
            if seconds <= 0:
                raise asyncio.TimeoutError
            return seconds

        try:
            manual = await asyncio.wait_for(
                self.sandbox.build_tools_manual(), timeout=remaining()
            )
            system_prompt += "\nConnected MCP tools\n" + manual
            for iteration in range(1, self.max_iterations + 1):
                output_budget = self.max_output_tokens - output_tokens
                if output_budget <= 0:
                    error = "Output token budget exhausted"
                    break
                
                input_estimate = (
                    len(system_prompt.encode("utf-8"))
                    + len(user_prompt.encode("utf-8"))
                    + 128
                )
                if input_tokens + input_estimate > self.max_input_tokens:
                    error = "Remaining input budget is too small for the next prompt"
                    break

                wait_seconds = remaining()
                total_requests += 1
                response = await asyncio.wait_for(
                    asyncio.to_thread(
                        self.llm_client.generate, system_prompt, user_prompt, output_budget
                    ),
                    timeout=wait_seconds,
                )
                total_requests += response.retries
                input_tokens += response.input_tokens
                output_tokens += response.output_tokens
                step = StepMetrics(
                    step=iteration,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    request_time_ms=response.request_time_ms,
                    api_url=response.api_url,
                    model_name=response.model_name,
                    llm_output=response.content,
                    retries=response.retries,
                )
                steps.append(step)

                if input_tokens > self.max_input_tokens or output_tokens > self.max_output_tokens:
                    error = "The provider reported usage above the token budget"
                    break

                try:
                    code = extract_python_code(response.content)
                except CodeExtractionError as extraction_error:
                    step.sandbox_output = str(extraction_error)
                else:
                    step.sandbox_input = code
                    result = await asyncio.wait_for(
                        self.sandbox.execute(code), timeout=remaining()
                    )
                    step.sandbox_output = format_observation(result)
                    if result.final_answer is not None:
                        verification = await asyncio.wait_for(
                            self.sandbox.execute("get_patch()"), timeout=remaining()
                        )
                        diff = verification.tool_output
                        if (
                            verification.error is None
                            and diff
                            and diff.startswith("diff --git ")
                            and result.final_answer == diff
                        ):
                            patch = diff
                            break
                        step.sandbox_output += (
                            "\nSubmission rejected. Submit the current non-empty "
                            "repository diff with final_answer(get_patch())."
                        )

                user_prompt += (
                    f"\n\nStep {iteration}\nPython:\n{step.sandbox_input}\n"
                    f"Observation:\n{step.sandbox_output}"
                )
            else:
                error = "Maximum number of iterations reached"
        except asyncio.TimeoutError:
            error = "Agent execution timed out"
        except (LLMClientError, MCPClientError) as execution_error:
            error = str(execution_error)

        return SolutionOutput(
            task_id=task.instance_id,
            benchmark="swebench",
            success=bool(patch),
            solution=patch,
            iterations=len(steps),
            total_requests=total_requests,
            total_input_tokens=input_tokens,
            total_output_tokens=output_tokens,
            total_time_seconds=time.monotonic() - started,
            system_prompt=system_prompt,
            steps=steps,
            error=error,
        )
