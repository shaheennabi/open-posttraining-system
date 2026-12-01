"""Trusted container-exec client for loopback-only episode inspection."""

import json
import sys
import urllib.request


path = "/health" if sys.argv[1:] == ["--health"] else "/snapshot"
with urllib.request.urlopen(f"http://127.0.0.1:8081{path}", timeout=3) as response:
    if path == "/snapshot":
        print(json.dumps(json.load(response), ensure_ascii=False))
