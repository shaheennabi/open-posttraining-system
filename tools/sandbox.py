"""Interface required from a future isolated execution environment."""

from __future__ import annotations

from typing import Protocol, TypedDict

class SandboxOperationError(Exception):
    """Expected operation failure reported by a concrete isolated sandbox."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class DirectoryEntry(TypedDict):
    name: str
    path: str
    is_file: bool
    is_directory: bool
    is_symlink: bool
    size_bytes: int


class WriteResult(TypedDict):
    path: str
    bytes_written: int


class CommandResult(TypedDict):
    exit_code: int
    stdout: str
    stderr: str


class Sandbox(Protocol):
    """Operations a future isolated sandbox must implement.

    The implementation must constrain paths to its workspace, disable network access
    by default, and enforce execution time and resource limits. No host implementation
    is provided at this stage.
    """

    def list_directory(self, path: str) -> list[DirectoryEntry]: ...

    def read_file(self, path: str) -> str: ...

    def write_file(self, path: str, content: str) -> WriteResult: ...

    def execute_command(self, command: str, working_directory: str | None = None) -> CommandResult: ...
