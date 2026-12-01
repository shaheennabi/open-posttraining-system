#!/usr/bin/env python3
"""Bounded command runner executed inside the sandbox container."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading

from sandbox_paths import SandboxPathError, open_workspace_directory


def main() -> int:
    working_directory, timeout_seconds, kill_grace_seconds, max_output_bytes, command = sys.argv[1:6]
    timeout_seconds = float(timeout_seconds)
    kill_grace_seconds = float(kill_grace_seconds)
    max_output_bytes = int(max_output_bytes)
    try:
        directory_fd = open_workspace_directory(working_directory)
    except SandboxPathError as exc:
        _emit({"error": {"code": exc.code, "message": exc.message}})
        return 2

    try:
        os.fchdir(directory_fd)
    finally:
        os.close(directory_fd)

    process = subprocess.Popen(
        ["/bin/sh", "-c", command],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        close_fds=True,
    )
    stdout = _BoundedCapture(max_output_bytes)
    stderr = _BoundedCapture(max_output_bytes)
    readers = [
        threading.Thread(target=stdout.read, args=(process.stdout,), daemon=True),
        threading.Thread(target=stderr.read, args=(process.stderr,), daemon=True),
    ]
    for reader in readers:
        reader.start()

    timed_out = False
    try:
        process.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        _signal_group(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=kill_grace_seconds)
        except subprocess.TimeoutExpired:
            _signal_group(process.pid, signal.SIGKILL)
            process.wait()
    finally:
        # A shell can leave background children behind even after it exits.
        _signal_group(process.pid, signal.SIGKILL)
        for reader in readers:
            reader.join()

    _emit({
        "exit_code": 124 if timed_out else process.returncode,
        "stdout": stdout.text(),
        "stderr": stderr.text(),
        "timed_out": timed_out,
    })
    return 0


class _BoundedCapture:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.data = bytearray()
        self.truncated = False

    def read(self, stream) -> None:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                return
            remaining = self.limit - len(self.data)
            if remaining > 0:
                self.data.extend(chunk[:remaining])
            if len(chunk) > remaining:
                self.truncated = True

    def text(self) -> str:
        marker = b"\n...[truncated]"
        if self.truncated:
            data = bytes(self.data[:max(0, self.limit - len(marker))]) + marker
        else:
            data = bytes(self.data)
        return data.decode("utf-8", errors="replace")


def _signal_group(process_id: int, signum: int) -> None:
    try:
        os.killpg(process_id, signum)
    except ProcessLookupError:
        pass


def _emit(result: dict[str, object]) -> None:
    sys.stdout.write(json.dumps(result, ensure_ascii=True, separators=(",", ":")))


if __name__ == "__main__":
    raise SystemExit(main())
