#!/usr/bin/env python3
"""Remove the volume marker and optionally start the episode browser service."""

import os
import subprocess
import time
import urllib.error
import urllib.request

try:
    os.unlink("/workspace/.volume-init")
except FileNotFoundError:
    pass

if os.environ.get("SANDBOX_ENABLE_BROWSER") == "1":
    subprocess.Popen(
        ["/usr/local/bin/python3", "-B", "/opt/browser/browser_server.py"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    for _ in range(200):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8765/health", timeout=0.2):
                break
        except (OSError, urllib.error.URLError):
            time.sleep(0.1)
    else:
        raise RuntimeError("browser service did not start")

os.execvp("sleep", ["sleep", "infinity"])
