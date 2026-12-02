import asyncio
import json
from subprocess import CompletedProcess, run

import pytest

import mcp_tools_swebench as tools
from agent_smith import swebench_docker, swebench_workspace
from agent_smith.agent.swebench_agent import SWEBenchAgent
from agent_smith.llm_client import LLMResponse
from agent_smith.sandbox.executor import SandboxResult
from agent_smith.task_loader import load_swebench_task


TASK = {
    "instance_id": "example__calculator-1",
    "problem_statement": "Return the square of the argument.",
    "docker_image": "example/calculator:test",
    "eval_script": "python -m pytest",
}


def test_load_task_and_explore_workspace(tmp_path, monkeypatch):
    task_file = tmp_path / "task.json"
    task_file.write_text(json.dumps(TASK))
    assert load_swebench_task(task_file).eval_script == "python -m pytest"

    workspace = tmp_path / "testbed"
    workspace.mkdir()
    monkeypatch.setattr(swebench_workspace, "ROOT", workspace)
    source = workspace / "calculator.py"
    source.write_text("def square(x):\n    return x\n\nprint(square(3))\n")

    assert swebench_workspace.read_file("calculator.py", 2, 2) == "2:     return x"
    assert swebench_workspace.list_files(".", "*.py") == str(source)
    assert swebench_workspace.search_code("return", "*.py") == f"{source}:2     return x"
    assert swebench_workspace.search_function_or_class_definition_in_code("square") == (
        f"{source}:1 def square(x):"
    )
    assert swebench_workspace.find_references("square", "calculator.py", 1) == (
        f"{source}:4 print(square(3))"
    )
    swebench_workspace.edit_file("calculator.py", "return x", "return x * x")
    assert "return x * x" in source.read_text()
    with pytest.raises(ValueError):
        swebench_workspace.read_file("../task.json")


def test_container_cleanup_after_failure(monkeypatch):
    calls = []

    def docker(*args, **kwargs):
        calls.append(args)
        return CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(swebench_docker, "docker", docker)
    with pytest.raises(RuntimeError, match="agent failed"):
        with swebench_docker.benchmark_container("image", timeout=10) as container:
            raise RuntimeError("agent failed")
    assert calls[0][0] == "run"
    assert "--network" in calls[0] and "none" in calls[0]
    assert calls[1] == ("rm", "--force", container)


def test_get_patch_preserves_diff_and_eval_script_is_read_from_task(tmp_path, monkeypatch):
    patch = "diff --git a/calculator.py b/calculator.py\n"
    calls = []

    def execute(*args, **kwargs):
        calls.append((args, kwargs))
        return CompletedProcess(args, 0, patch if "diff" in args else "", "")

    task_file = tmp_path / "task.json"
    task_file.write_text(json.dumps(TASK))
    monkeypatch.setenv("SWEBENCH_TASK_FILE", str(task_file))
    monkeypatch.setattr(tools, "_execute", execute)
    assert tools.get_patch() == patch
    assert json.loads(tools.run_tests())["exit_code"] == 0
    assert calls[-1][1]["stdin"] == TASK["eval_script"]


def test_get_patch_includes_a_new_file(tmp_path, monkeypatch):
    def git(*args):
        return run(
            ["git", *args], cwd=tmp_path, capture_output=True, text=True, check=True
        )

    git("init", "-q")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "commit", "--allow-empty", "-qm", "initial")
    (tmp_path / "calculator.py").write_text("def square(value): return value * value\n")
    monkeypatch.setattr(tools, "_execute", lambda _, *args: git(*args))
    patch = tools.get_patch()
    assert patch.startswith("diff --git a/calculator.py b/calculator.py\n")
    assert "+def square(value): return value * value" in patch


@pytest.mark.asyncio
async def test_agent_returns_repository_patch_and_metrics(tmp_path, monkeypatch):
    task_file = tmp_path / "task.json"
    task_file.write_text(json.dumps(TASK))
    patch = "diff --git a/calculator.py b/calculator.py\n"

    # Keep this unit test independent of thread and network scheduling.
    async def to_thread(call, *args):
        return call(*args)

    monkeypatch.setattr(asyncio, "to_thread", to_thread)

    class LLM:
        def generate(self, system_prompt, user_prompt, max_output_tokens):
            assert "Tool: get_patch" in system_prompt
            assert TASK["problem_statement"] in user_prompt
            assert max_output_tokens == 10_000
            return LLMResponse(
                content="```python\nfinal_answer(get_patch())\n```",
                input_tokens=100,
                output_tokens=12,
                request_time_ms=5,
                model_name="fake-model",
                api_url="https://fake.example/v1",
            )

    class Sandbox:
        async def build_tools_manual(self):
            return "Tool: get_patch"

        async def execute(self, code):
            if code == "final_answer(get_patch())":
                return SandboxResult(final_answer=patch)
            assert code == "get_patch()"
            return SandboxResult(tool_output=patch)

    result = await SWEBenchAgent(LLM(), Sandbox()).run(load_swebench_task(task_file))
    assert result.success, result.error
    assert result.solution == patch
    assert result.total_input_tokens == 100
    assert result.steps[0].sandbox_input == "final_answer(get_patch())"
