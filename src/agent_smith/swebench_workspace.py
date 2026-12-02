"""Filesystem tool operations executed by Python inside the benchmark container."""

import ast
import fnmatch
import json
import os
import re
import sys
from pathlib import Path


ROOT = Path("/testbed").resolve()


def repository_path(value: str) -> Path:
    path = (ROOT / value).resolve()
    relative = path.relative_to(ROOT)
    if ".git" in relative.parts:
        raise ValueError("Git metadata is outside the editable workspace")
    return path


def matching_files(directory: str, pattern: str):
    base = repository_path(directory)
    if not base.is_dir():
        raise ValueError(f"Directory not found: {directory}")
    for current, directories, filenames in os.walk(base):
        directories[:] = sorted(name for name in directories if name != ".git")
        for name in sorted(filenames):
            path = Path(current) / name
            relative = path.relative_to(base).as_posix()
            if name != ".git" and not path.is_symlink() and path.is_file():
                if fnmatch.fnmatch(relative, pattern):
                    yield path


def read_file(filepath: str, start_line: int = 1, end_line: int | None = None) -> str:
    if start_line < 1 or (end_line is not None and end_line < start_line):
        raise ValueError("Use a 1-based, inclusive line range")
    lines = repository_path(filepath).read_text(encoding="utf-8").splitlines()
    return "\n".join(
        f"{number}: {line}"
        for number, line in enumerate(lines[start_line - 1:end_line], start_line)
    )


def edit_file(filepath: str, old_str: str, new_str: str) -> str:
    path = repository_path(filepath)
    with path.open(encoding="utf-8", newline="") as source:
        content = source.read()
    if not old_str or content.count(old_str) != 1:
        raise ValueError("old_str must match exactly once")
    with path.open("w", encoding="utf-8", newline="") as destination:
        destination.write(content.replace(old_str, new_str, 1))
    return f"Updated {path}"


def list_files(directory: str = ".", pattern: str = "*") -> str:
    return "\n".join(str(path) for path in matching_files(directory, pattern))


def search_code(pattern: str, file_pattern: str = "*") -> str:
    expression = re.compile(pattern)
    matches = []
    for path in matching_files(".", file_pattern):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError):
            continue
        if any("\x00" in line for line in lines):
            continue
        matches.extend(
            f"{path}:{number} {line}"
            for number, line in enumerate(lines, 1)
            if expression.search(line)
        )
    return "\n".join(matches)


def search_function_or_class_definition_in_code(name: str) -> str:
    matches = []
    for path in matching_files(".", "*.py"):
        try:
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text)
        except (OSError, UnicodeError, SyntaxError):
            continue
        lines = text.splitlines()
        definitions = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        for node in ast.walk(tree):
            if isinstance(node, definitions) and node.name == name:
                matches.append(f"{path}:{node.lineno} {lines[node.lineno - 1]}")
    return "\n".join(matches)


def find_references(name: str, filepath: str, line: int) -> str:
    location = repository_path(filepath)
    if line < 1 or not location.is_file():
        raise ValueError("Provide an existing source file and a positive line number")
    matches = search_code(rf"\b{re.escape(name)}\b", "*.py")
    return "\n".join(
        match for match in matches.splitlines() if not match.startswith(f"{location}:{line} ")
    )


OPERATIONS = {
    operation.__name__: operation
    for operation in (
        read_file, edit_file, list_files, search_code,
        search_function_or_class_definition_in_code, find_references,
    )
}

if __name__ == "__main__":
    request = json.load(sys.stdin)
    try:
        print(OPERATIONS[request["operation"]](**request["arguments"]))
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
