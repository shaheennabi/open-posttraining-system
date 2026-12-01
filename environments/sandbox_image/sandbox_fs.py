"""Filesystem operations executed only inside the Docker sandbox container."""

from __future__ import annotations

import json
import os
import stat
import sys

from sandbox_paths import SandboxPathError, open_workspace_directory, open_workspace_file, workspace_path


def main() -> int:
    operation, path, max_file_bytes, max_output_bytes = sys.argv[1:5]
    max_file_bytes = int(max_file_bytes)
    max_output_bytes = int(max_output_bytes)
    try:
        if operation == "list_directory":
            output = _list_directory(path, max_output_bytes)
        elif operation == "read_file":
            output = _read_file(path, max_file_bytes)
        elif operation == "write_file":
            payload = json.load(sys.stdin)
            output = _write_file(path, payload.get("content"), max_file_bytes)
        else:
            raise SandboxPathError("unsupported_operation", "unsupported filesystem operation")
        encoded = json.dumps(output, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
        if len(encoded) > max_output_bytes:
            raise SandboxPathError("output_limit_exceeded", "filesystem result exceeds the output limit")
        sys.stdout.buffer.write(encoded)
        return 0
    except SandboxPathError as exc:
        _write_error(exc.code, exc.message)
        return 2
    except UnicodeError:
        _write_error("encoding_error", "file is not valid UTF-8")
        return 2
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        _write_error("filesystem_error", "workspace filesystem operation failed")
        return 2


def _list_directory(path: str, max_output_bytes: int) -> list[dict[str, object]]:
    directory_fd = open_workspace_directory(path)
    entries = []
    encoded_size = 2
    try:
        with os.scandir(os.dup(directory_fd)) as iterator:
            for entry in iterator:
                info = entry.stat(follow_symlinks=False)
                is_symlink = stat.S_ISLNK(info.st_mode)
                item = {
                    "name": entry.name,
                    "path": workspace_path(path).rstrip("/") + "/" + entry.name,
                    "is_file": stat.S_ISREG(info.st_mode),
                    "is_directory": stat.S_ISDIR(info.st_mode),
                    "is_symlink": is_symlink,
                    "size_bytes": info.st_size,
                }
                item_size = len(json.dumps(item, ensure_ascii=True, separators=(",", ":")).encode("utf-8"))
                if encoded_size + item_size + (1 if entries else 0) > max_output_bytes:
                    raise SandboxPathError("output_limit_exceeded", "directory listing exceeds the output limit")
                encoded_size += item_size + (1 if entries else 0)
                entries.append(item)
    finally:
        os.close(directory_fd)
    entries.sort(key=lambda item: str(item["name"]))
    return entries


def _read_file(path: str, max_file_bytes: int) -> dict[str, str]:
    descriptor, _ = open_workspace_file(path, os.O_RDONLY)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise SandboxPathError("not_a_file", "path is not a regular file")
        if info.st_size > max_file_bytes:
            raise SandboxPathError("file_too_large", "file exceeds the configured size limit")
        content = bytearray()
        while len(content) <= max_file_bytes:
            chunk = os.read(descriptor, min(65536, max_file_bytes + 1 - len(content)))
            if not chunk:
                break
            content.extend(chunk)
        if len(content) > max_file_bytes:
            raise SandboxPathError("file_too_large", "file exceeds the configured size limit")
        try:
            return {"content": content.decode("utf-8", errors="strict")}
        except UnicodeDecodeError as exc:
            raise SandboxPathError("encoding_error", "file is not valid UTF-8") from exc
    finally:
        os.close(descriptor)


def _write_file(path: str, content: object, max_file_bytes: int) -> dict[str, object]:
    if not isinstance(content, str):
        raise SandboxPathError("invalid_content", "file content must be text")
    encoded = content.encode("utf-8", errors="strict")
    if len(encoded) > max_file_bytes:
        raise SandboxPathError("file_too_large", "file exceeds the configured size limit")
    descriptor, full_path = open_workspace_file(
        path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode=0o600
    )
    try:
        view = memoryview(encoded)
        while view:
            written = os.write(descriptor, view)
            view = view[written:]
    finally:
        os.close(descriptor)
    return {"path": full_path, "bytes_written": len(encoded)}


def _write_error(code: str, message: str) -> None:
    sys.stdout.write(json.dumps({"error": {"code": code, "message": message}}))


if __name__ == "__main__":
    raise SystemExit(main())
