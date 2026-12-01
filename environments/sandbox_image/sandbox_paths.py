"""Linux container helpers for paths confined to the mounted workspace."""

from __future__ import annotations

import errno
import os
import posixpath


class SandboxPathError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def workspace_parts(path: str, workspace: str = "/workspace") -> tuple[str, ...]:
    """Validate a POSIX workspace path without consulting the host filesystem."""
    if not isinstance(path, str) or not path or "\x00" in path or "\\" in path:
        raise SandboxPathError("invalid_path", "path must be a non-empty POSIX path")
    try:
        path.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise SandboxPathError("invalid_path", "path is not valid UTF-8") from exc
    if ".." in path.split("/"):
        raise SandboxPathError("path_escape", "parent-directory traversal is not allowed")

    normalized = posixpath.normpath(path)
    if path.startswith("/"):
        if normalized == workspace:
            relative = ""
        elif normalized.startswith(workspace.rstrip("/") + "/"):
            relative = normalized[len(workspace.rstrip("/")) + 1:]
        else:
            raise SandboxPathError("path_escape", "path must remain inside /workspace")
    else:
        relative = normalized
    return tuple(part for part in relative.split("/") if part not in ("", "."))


def workspace_path(path: str, workspace: str = "/workspace") -> str:
    parts = workspace_parts(path, workspace)
    return posixpath.join(workspace, *parts) if parts else workspace


def open_workspace_directory(path: str, workspace: str = "/workspace") -> int:
    """Open each path component with O_NOFOLLOW, rejecting symlinks at every level."""
    parts = workspace_parts(path, workspace)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        descriptor = os.open(workspace, flags)
        for part in parts:
            child = os.open(part, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        return descriptor
    except OSError as exc:
        if "descriptor" in locals():
            os.close(descriptor)
        raise _path_error(exc) from exc


def open_workspace_file(path: str, flags: int, mode: int = 0o600,
                        workspace: str = "/workspace") -> tuple[int, str]:
    """Open a workspace file relative to a no-follow directory descriptor."""
    parts = workspace_parts(path, workspace)
    if not parts:
        raise SandboxPathError("invalid_path", "a file path is required")
    parent_path = posixpath.join(workspace, *parts[:-1]) if len(parts) > 1 else workspace
    parent_fd = open_workspace_directory(parent_path, workspace)
    try:
        descriptor = os.open(parts[-1], flags | os.O_NOFOLLOW, mode, dir_fd=parent_fd)
    except OSError as exc:
        raise _path_error(exc) from exc
    finally:
        os.close(parent_fd)
    return descriptor, posixpath.join(workspace, *parts)


def _path_error(exc: OSError) -> SandboxPathError:
    if exc.errno == errno.ENOENT:
        return SandboxPathError("not_found", "path does not exist")
    if exc.errno == errno.ENOTDIR:
        return SandboxPathError("not_directory", "a path component is not a directory")
    if exc.errno in (errno.ELOOP, errno.EMLINK):
        return SandboxPathError("symlink_disallowed", "symbolic links are not allowed in workspace paths")
    if exc.errno in (errno.EACCES, errno.EPERM):
        return SandboxPathError("permission_denied", "permission denied")
    return SandboxPathError("filesystem_error", "workspace filesystem operation failed")
