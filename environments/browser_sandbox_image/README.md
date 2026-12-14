# Browser sandbox image: isolated Playwright control service

This folder contains the browser service source and its Dockerfile. The service owns one headless Playwright Chromium page inside a sandbox container. The image seeds `/workspace/bookmarks.txt` into each new workspace volume. Host-side tools send allowlisted operations to it; the agent does not receive a raw browser object.

## How browser calls travel

~~~mermaid
flowchart LR
  Agent[tool_call Action] --> Tool[BrowserTool]
  Tool --> Docker[DockerSandbox.browser_request]
  Docker --> Client[browser_client.py stdin/stdout bridge]
  Client --> HTTP[loopback POST /action]
  HTTP --> Session[BrowserSession.perform]
  Session --> Page[Playwright page restricted to Yojana Parivar]
  Page --> Response[bounded JSON result]
  Response --> Tool
~~~

## Files

- browser_server.py: persistent BrowserSession, origin restriction, page inspection, fresh element IDs, mutation allowlist, HTTP handler.
- browser_client.py: one-shot command-line bridge; reads JSON from stdin, POSTs to loopback service, writes bounded JSON to stdout.
- Dockerfile: installs Python/Playwright/Chromium, copies sandbox helpers, runs as a non-root user, and leaves the container waiting for an episode.

## Build and use

Build from repository root because the Dockerfile copies files from both image source folders:

~~~powershell
docker build -t open-posttraining-browser:stage8 -f environments/browser_sandbox_image/Dockerfile .
~~~

PortalEnvironment and DockerSandbox start and call this image. Normal application callers use the model-facing browser tools registered by PortalEnvironment; do not start the internal service directly for an agent.

## Internal service contract

The bridge sends JSON shaped like {"operation": "...", "arguments": {...}} to POST /action on 127.0.0.1:8765. Supported operation names are browser_navigate, browser_inspect, browser_click, browser_fill, browser_select, browser_set_checked, and browser_submit. GET /health is used for readiness.

Navigation is restricted to http://yojana-parivar:8080. Inspect returns page text and visible controls with short-lived element IDs. After a page mutation, those IDs become stale: inspect again before the next click/fill/select/submit. Request, response, body, control-count and text sizes are bounded in source/config.

## Errors and safety

BrowserFailure carries a safe code/message for unsupported operations, blocked origins, stale/unknown IDs, timeouts, and failed browser actions. The public application operations are still validated by tools/browser_tools.py and trusted dispatcher code. The service is configured with JavaScript disabled and service workers blocked. This is container-side browser restriction, not a claim of a complete host security proof.

tests/test_browser_tools.py covers adapter behavior. Live Chromium/portal execution requires the opt-in workflow and built images; mocked tests do not demonstrate it.
