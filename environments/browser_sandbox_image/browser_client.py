"""One-shot stdin/stdout bridge to the loopback-only persistent browser service."""

import json
import os
import sys
import urllib.error
import urllib.request


request = urllib.request.Request(
    "http://127.0.0.1:8765/action",
    data=sys.stdin.buffer.read(16385),
    headers={"Content-Type": "application/json"},
    method="POST",
)
try:
    timeout = int(os.environ.get("BROWSER_TIMEOUT_MS", "8000")) / 1000 + 5
    with urllib.request.urlopen(request, timeout=timeout) as response:
        sys.stdout.buffer.write(response.read(32769))
except urllib.error.HTTPError as exc:
    sys.stdout.buffer.write(exc.read(32769))
except (OSError, urllib.error.URLError):
    sys.stdout.buffer.write(json.dumps({
        "ok": False,
        "error": {"code": "browser_unavailable", "message": "browser service is unavailable"},
    }).encode("utf-8"))
