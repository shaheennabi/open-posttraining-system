"""Thin tool adapters that delegate all operations to an injected Sandbox."""

from __future__ import annotations

from collections.abc import Mapping

from core.types import JSONValue

from tools.contracts import ToolExecutionError, ToolSpec
from tools.sandbox import Sandbox, SandboxOperationError


def initial_sandbox_tools(sandbox: Sandbox) -> tuple[SandboxTool, ...]:
    """Create the four initial computer-tool adapters for one sandbox instance."""
    if not all(callable(getattr(sandbox, name, None)) for name in (
        "list_directory", "read_file", "write_file", "execute_command"
    )):
        raise TypeError("sandbox must implement all Sandbox operations")
    return (
        SandboxTool(sandbox, "list_directory"),
        SandboxTool(sandbox, "read_file"),
        SandboxTool(sandbox, "write_file"),
        SandboxTool(sandbox, "execute_command"),
    )


class SandboxTool:
    """One schema-checked adapter for a sandbox operation."""

    _definitions = {
        "list_directory": (
            "List files and directories at a path inside the isolated workspace.",
            {"path": "string"}, ["path"],
        ),
        "read_file": (
            "Read a file inside the isolated workspace.",
            {"path": "string"}, ["path"],
        ),
        "write_file": (
            "Create or modify a file inside the isolated workspace.",
            {"path": "string", "content": "string"}, ["path", "content"],
        ),
        "execute_command": (
            "Execute a command inside the isolated workspace sandbox. working_directory is optional; when omitted, the sandbox default directory is used.",
            {"command": "string", "working_directory": "string"}, ["command"],
        ),
    }

    def __init__(self, sandbox: Sandbox, name: str) -> None:
        if name not in self._definitions:
            raise ValueError(f"unsupported sandbox tool: {name}")
        self._sandbox = sandbox
        description, properties, required = self._definitions[name]
        self.spec = ToolSpec(
            name=name,
            description=description,
            input_schema={
                "type": "object",
                "properties": {key: {"type": value} for key, value in properties.items()},
                "required": required,
                "additionalProperties": False,
            },
        )

    def execute(self, arguments: Mapping[str, JSONValue]) -> JSONValue:
        try:
            if self.spec.name == "list_directory":
                result = self._sandbox.list_directory(arguments["path"])
                if not isinstance(result, list) or any(
                    not isinstance(entry, Mapping)
                    or not isinstance(entry.get("name"), str)
                    or not isinstance(entry.get("path"), str)
                    or not isinstance(entry.get("is_file"), bool)
                    or not isinstance(entry.get("is_directory"), bool)
                    or not isinstance(entry.get("is_symlink"), bool)
                    or isinstance(entry.get("size_bytes"), bool)
                    or not isinstance(entry.get("size_bytes"), int)
                    or entry["size_bytes"] < 0
                    for entry in result
                ):
                    raise TypeError("sandbox list_directory returned an entry with invalid metadata")
                return result
            if self.spec.name == "read_file":
                result = self._sandbox.read_file(arguments["path"])
                if not isinstance(result, str):
                    raise TypeError("sandbox read_file must return text")
                return {"content": result}
            if self.spec.name == "write_file":
                result = self._sandbox.write_file(arguments["path"], arguments["content"])
                if (not isinstance(result, Mapping) or not isinstance(result.get("path"), str)
                        or isinstance(result.get("bytes_written"), bool)
                        or not isinstance(result.get("bytes_written"), int)
                        or result["bytes_written"] < 0):
                    raise TypeError("sandbox write_file must return path and nonnegative bytes_written")
                return dict(result)
            result = self._sandbox.execute_command(
                arguments["command"], arguments.get("working_directory")
            )
            if not isinstance(result, Mapping) or set(result) != {"exit_code", "stdout", "stderr"}:
                raise TypeError("sandbox execute_command must return exit_code, stdout, and stderr")
            if (isinstance(result["exit_code"], bool) or not isinstance(result["exit_code"], int)
                    or not isinstance(result["stdout"], str) or not isinstance(result["stderr"], str)):
                raise TypeError("sandbox command result has invalid field types")
            return dict(result)
        except SandboxOperationError as exc:
            raise ToolExecutionError(exc.code, exc.message) from exc
