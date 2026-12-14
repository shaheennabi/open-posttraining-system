"""Persistent, origin-restricted Playwright service for one sandbox container."""

from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlsplit

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright


ALLOWED_ORIGIN = "http://yojana-parivar:8080"
MAX_BODY_BYTES = 16384
MAX_RESPONSE_BYTES = int(os.environ.get("BROWSER_MAX_RESPONSE_BYTES", "24576"))
MAX_TEXT_CHARS = 10000
MAX_CONTROLS = 80
TIMEOUT_MS = int(os.environ.get("BROWSER_TIMEOUT_MS", "8000"))


class BrowserFailure(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class BrowserSession:
    """Own one browser context and the current page's short-lived element handles."""

    def __init__(self) -> None:
        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"],
        )
        self._context = self._browser.new_context(
            service_workers="block", java_script_enabled=False, accept_downloads=False
        )
        self._context.route("**/*", self._route)
        self._page = self._context.new_page()
        self._page.set_default_timeout(TIMEOUT_MS)
        self._page.set_default_navigation_timeout(TIMEOUT_MS)
        self._revision = 0
        self._elements: dict[str, object] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _route(route) -> None:
        url = urlsplit(route.request.url)
        origin = f"{url.scheme}://{url.netloc}"
        if origin == ALLOWED_ORIGIN and not url.username and not url.password:
            route.continue_()
        else:
            route.abort("blockedbyclient")

    def close(self) -> None:
        with self._lock:
            self._context.close()
            self._browser.close()
            self._playwright.stop()

    def perform(self, operation: str, arguments: dict) -> dict:
        with self._lock:
            try:
                if operation == "browser_navigate":
                    return self._navigate(arguments["url"])
                if operation == "browser_inspect":
                    return self._inspect()
                if operation == "browser_click":
                    return self._mutate(arguments["element_id"], "click")
                if operation == "browser_fill":
                    return self._mutate(arguments["element_id"], "fill", arguments["value"])
                if operation == "browser_select":
                    return self._mutate(arguments["element_id"], "select", arguments["value"])
                if operation == "browser_set_checked":
                    return self._mutate(arguments["element_id"], "checked", arguments["checked"])
                if operation == "browser_submit":
                    return self._mutate(arguments["element_id"], "submit")
                raise BrowserFailure("unsupported_operation", "unsupported browser operation")
            except BrowserFailure:
                raise
            except PlaywrightTimeoutError as exc:
                raise BrowserFailure("browser_timeout", "browser operation exceeded its time limit") from exc
            except Exception as exc:
                raise BrowserFailure("browser_operation_failed", f"browser operation failed: {type(exc).__name__}") from exc

    def _navigate(self, url: str) -> dict:
        parsed = urlsplit(url)
        if (parsed.scheme, parsed.netloc) != ("http", "yojana-parivar:8080"):
            raise BrowserFailure("blocked_origin", "browser navigation is limited to Yojana Parivar")
        if parsed.username or parsed.password or (parsed.path and not parsed.path.startswith("/")):
            raise BrowserFailure("invalid_url", "browser URL is not allowed")
        if not parsed.path:
            url = url + "/"
        response = self._page.goto(url, wait_until="domcontentloaded")
        self._advance()
        if response is not None and response.status >= 400:
            raise BrowserFailure("http_error", f"portal returned HTTP {response.status}")
        return {"url": self._page.url, "title": self._page.title()[:200]}

    def _inspect(self) -> dict:
        self._elements.clear()
        content = self._page.locator("body").inner_text(timeout=TIMEOUT_MS)[:MAX_TEXT_CHARS]
        controls = self._page.locator("input, textarea, select, button, a[href]")
        found = []
        for index in range(min(controls.count(), MAX_CONTROLS)):
            locator = controls.nth(index)
            if not locator.is_visible():
                continue
            tag = locator.evaluate("element => element.tagName.toLowerCase()")
            attrs = locator.evaluate(
                "element => ({type: element.getAttribute('type') || '', name: element.getAttribute('name') || '', "
                "id: element.id || '', placeholder: element.getAttribute('placeholder') || '', "
                "aria: element.getAttribute('aria-label') || '', value: element.value || '', "
                "label: Array.from(element.labels || []).map(label => label.innerText.trim()).join(' '), "
                "text: (element.innerText || element.textContent || '').trim().slice(0, 200), "
                "checked: !!element.checked})"
            )
            label = attrs["aria"] or attrs["label"] or attrs["placeholder"] or attrs["text"] or attrs["name"] or attrs["id"]
            element_id = f"r{self._revision}-e{index}"
            self._elements[element_id] = locator
            entry = {
                "element_id": element_id,
                "tag": tag,
                "type": attrs["type"],
                "name": attrs["name"],
                "label": label[:200],
            }
            if tag == "select":
                entry["options"] = locator.locator("option").evaluate_all(
                    "options => options.slice(0, 40).map(option => ({value: option.value, label: option.label}))"
                )
            elif tag in ("input", "textarea"):
                entry["value"] = attrs["value"][:300]
                if attrs["type"] in ("checkbox", "radio"):
                    entry["checked"] = attrs["checked"]
            found.append(entry)
        return {"url": self._page.url, "title": self._page.title()[:200], "text": content, "controls": found}

    def _mutate(self, element_id: str, action: str, value=None) -> dict:
        locator = self._element(element_id)
        if action == "click":
            locator.click(timeout=TIMEOUT_MS)
        elif action == "fill":
            if len(value.encode("utf-8")) > 2000:
                raise BrowserFailure("value_too_large", "field value exceeds the configured limit")
            locator.fill(value, timeout=TIMEOUT_MS)
        elif action == "select":
            locator.select_option(value=value, timeout=TIMEOUT_MS)
        elif action == "checked":
            locator.set_checked(value, timeout=TIMEOUT_MS)
        elif action == "submit":
            tag = locator.evaluate("element => element.tagName.toLowerCase()")
            kind = locator.get_attribute("type") or ""
            if not (tag == "button" and kind in ("", "submit") or tag == "input" and kind == "submit"):
                raise BrowserFailure("not_submit_control", "browser_submit requires a visible submit button")
            locator.click(timeout=TIMEOUT_MS)
        self._advance()
        return {"url": self._page.url, "title": self._page.title()[:200]}

    def _element(self, element_id: str):
        if not isinstance(element_id, str) or not element_id.startswith(f"r{self._revision}-"):
            raise BrowserFailure("stale_element", "element ID is stale; inspect the current page again")
        locator = self._elements.get(element_id)
        if locator is None:
            raise BrowserFailure("unknown_element", "element ID is not present on the current page")
        return locator

    def _advance(self) -> None:
        self._revision += 1
        self._elements.clear()


SESSION: BrowserSession | None = None


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path != "/health":
            self.send_error(404)
            return
        self._send(200, {"ok": True})

    def do_POST(self) -> None:
        if self.path != "/action":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY_BYTES:
                raise BrowserFailure("invalid_request", "browser request size is invalid")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict) or set(payload) != {"operation", "arguments"}:
                raise BrowserFailure("invalid_request", "browser request must contain operation and arguments")
            result = SESSION.perform(payload["operation"], payload["arguments"])
            body = json.dumps({"ok": True, "result": result}, ensure_ascii=False).encode("utf-8")
            if len(body) > MAX_RESPONSE_BYTES:
                raise BrowserFailure("response_too_large", "browser response exceeds its size limit")
            self._raw(200, body)
        except BrowserFailure as exc:
            self._send(400, {"ok": False, "error": {"code": exc.code, "message": str(exc)}})
        except (ValueError, TypeError, KeyError, json.JSONDecodeError):
            self._send(400, {"ok": False, "error": {"code": "invalid_arguments", "message": "browser arguments are invalid"}})

    def _send(self, status: int, value: dict) -> None:
        self._raw(status, json.dumps(value).encode("utf-8"))

    def _raw(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:
        return


if __name__ == "__main__":
    SESSION = BrowserSession()
    # Playwright's synchronous API is bound to the thread that created it.
    # Serve actions on this same main thread instead of ThreadingHTTPServer workers.
    HTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
