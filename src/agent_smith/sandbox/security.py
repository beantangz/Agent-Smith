import builtins
import os
import socket
from pathlib import Path
from typing import Any, Callable


NETWORK_MODULES = { # liste des modules réseau banni, ils ne sont pas dans la config, et ils ne doivnt pas y etre
    "socket",
    "_socket",
    "urllib",
    "http",
    "httpx",
    "requests",
    "ftplib",
    "smtplib",
    "telnetlib",
    "asyncio",
}


SAFE_BUILTIN_NAMES = { # fonctions acceptées dans le sandbox
    "__build_class__",
    "abs",
    "all",
    "any",
    "ascii",
    "bin",
    "bool",
    "bytearray",
    "bytes",
    "callable",
    "chr",
    "classmethod",
    "complex",
    "dict",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "format",
    "frozenset",
    "hash",
    "hex",
    "int",
    "isinstance",
    "issubclass",
    "iter",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "object",
    "oct",
    "ord",
    "pow",
    "print",
    "property",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "staticmethod",
    "str",
    "sum",
    "super",
    "tuple",
    "type",
    "zip",
    "BaseException",
    "Exception",
    "ArithmeticError",
    "AssertionError",
    "AttributeError",
    "EOFError",
    "ImportError",
    "IndexError",
    "KeyError",
    "LookupError",
    "MemoryError",
    "NameError",
    "NotImplementedError",
    "OSError",
    "OverflowError",
    "RuntimeError",
    "StopIteration",
    "SyntaxError",
    "TypeError",
    "ValueError",
    "ZeroDivisionError",
}


def _is_import_authorized(
    module_name: str,
    authorized_imports: list[str],
) -> bool:
    """Check whether a module matches the import allowlist."""

    for authorized_name in authorized_imports:
        if authorized_name.endswith(".*"):
            package_name = authorized_name[:-2]

            if (
                module_name == package_name
                or module_name.startswith(
                    f"{package_name}."
                )
            ):
                return True

        elif module_name == authorized_name:
            return True

    return False


def create_safe_import(
    authorized_imports: list[str],
) -> Callable[..., Any]:
    """Create an import function restricted by an allowlist."""

    original_import = builtins.__import__

    def safe_import(
        name: str,
        globals: dict[str, Any] | None = None,
        locals: dict[str, Any] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        root_module = name.split(".")[0]

        if root_module in NETWORK_MODULES:
            raise ImportError(
                f"Network module '{name}' is not allowed"
            )

        if not _is_import_authorized(
            name,
            authorized_imports,
        ):
            raise ImportError(
                f"Import of module '{name}' is not allowed"
            )

        return original_import(
            name,
            globals,
            locals,
            fromlist,
            level,
        )

    return safe_import

def _is_path_allowed(
    requested_path: Path,
    allowed_directories: list[str],
) -> bool:
    """Check whether a path is inside an allowed directory."""

    resolved_path = requested_path.resolve()

    for directory in allowed_directories:
        allowed_path = Path(directory).resolve()

        if (
            resolved_path == allowed_path
            or allowed_path in resolved_path.parents
        ):
            return True

    return False


def create_safe_open(
    allowed_directories: list[str],
) -> Callable[..., Any]:
    """Create an open function restricted to allowed paths."""

    original_open = builtins.open

    def safe_open(
        file: str | os.PathLike[str],
        mode: str = "r",
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if isinstance(file, int):
            raise PermissionError(
                "Opening file descriptors is not allowed"
            )

        requested_path = Path(file)

        if not _is_path_allowed(
            requested_path,
            allowed_directories,
        ):
            raise PermissionError(
                f"Access to path '{requested_path}' "
                "is not allowed"
            )

        return original_open(
            requested_path,
            mode,
            *args,
            **kwargs,
        )

    return safe_open

def create_restricted_builtins(
    authorized_imports: list[str],
    allowed_directories: list[str],
) -> dict[str, Any]:
    """Build the builtin namespace exposed to untrusted code."""

    restricted_builtins = {
        name: getattr(builtins, name)
        for name in SAFE_BUILTIN_NAMES
    }

    restricted_builtins["__import__"] = (
        create_safe_import(authorized_imports)
    )

    restricted_builtins["open"] = create_safe_open(
        allowed_directories
    )

    return restricted_builtins

def block_network_access() -> None:
    """Disable socket creation inside the sandbox process."""

    def denied_socket(*args: Any, **kwargs: Any) -> Any:
        raise PermissionError(
            "Network access is not allowed"
        )

    socket.socket = denied_socket  # type: ignore[assignment]
    socket.create_connection = denied_socket
    socket.socketpair = denied_socket  # type: ignore[assignment]