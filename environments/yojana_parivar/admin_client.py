"""Trusted container-exec client for loopback-only episode inspection."""

import json
import sys
from urllib.parse import quote
from urllib.error import HTTPError
from urllib.request import Request
import urllib.request


args = sys.argv[1:]
base = "http://127.0.0.1:8081"
if args == ["--health"]:
    request = Request(base + "/health")
elif args in ([], ["--snapshot"]):
    request = Request(base + "/snapshot")
elif len(args) == 3 and args[0] == "--bank-tool":
    operation = args[1]
    arguments = json.loads(args[2])
    if operation == "check_balance":
        request = Request(
            base + "/bank/balance",
            data=json.dumps(arguments).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    elif operation == "inspect_application":
        application_id = arguments.get("application_id")
        path = "/bank/pending" if application_id is None else "/bank/applications/" + quote(application_id, safe="")
        request = Request(base + path)
    elif operation in {"verify_beneficiary", "release_disbursement", "send_money"}:
        path = {
            "verify_beneficiary": "/bank/verify",
            "release_disbursement": "/bank/release",
            "send_money": "/bank/transfer",
        }[operation]
        request = Request(
            base + path,
            data=json.dumps(arguments).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    else:
        raise SystemExit("unsupported bank tool")
else:
    raise SystemExit("expected --health, --snapshot, or --bank-tool operation arguments-json")

try:
    with urllib.request.urlopen(request, timeout=3) as response:
        print(json.dumps(json.load(response), ensure_ascii=False))
except HTTPError as exc:
    try:
        message = json.load(exc).get("error", "bank admin operation failed")
    except (json.JSONDecodeError, AttributeError):
        message = "bank admin operation failed"
    print(json.dumps({"error": message}, ensure_ascii=False))
    raise SystemExit(2)
