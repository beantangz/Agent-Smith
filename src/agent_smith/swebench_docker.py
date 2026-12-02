"""Lifecycle and command execution for a SWE-bench container."""

import subprocess
from contextlib import contextmanager
from typing import Iterator
from uuid import uuid4


TESTBED = "/testbed"


class DockerError(RuntimeError):
    pass


def docker(*args: str, timeout: float, stdin: str | None = None) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["docker", *args],
            input=stdin,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise DockerError(str(error)) from error


@contextmanager
def benchmark_container(image: str, *, timeout: float) -> Iterator[str]:
    name = f"agent-smith-swebench-{uuid4().hex}"
    failure: BaseException | None = None
    try:
        result = docker(
            "run", "--detach", "--name", name, "--network", "none",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--entrypoint", "/bin/sh", "--workdir", TESTBED,
            "--env", f"TESTBED_PATH={TESTBED}",
            "--", image, "-c", "exec sleep infinity",
            timeout=timeout,
        )
        if result.returncode:
            raise DockerError(result.stderr.strip() or "Could not start benchmark container")
        yield name
    except BaseException as error:
        failure = error
        raise
    finally:
        try:
            result = docker("rm", "--force", name, timeout=15)
            if result.returncode and not any(
                message in result.stderr.lower()
                for message in ("no such container", "no container with name")
            ):
                raise DockerError(result.stderr.strip() or "Could not remove benchmark container")
        except DockerError as cleanup_error:
            if failure is None:
                raise
            raise failure from cleanup_error


def exec_in_container(
    container: str, *args: str, stdin: str | None = None, seconds: int = 60
) -> subprocess.CompletedProcess[str]:
    return docker(
        "exec", "-i", "--workdir", TESTBED, "--", container,
        "timeout", "-k", "2", str(seconds), *args,
        stdin=stdin, timeout=seconds + 5,
    )
