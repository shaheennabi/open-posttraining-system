# Sandbox image: bounded workspace operations

This directory contains the code copied into the Docker sandbox image. The host-side DockerSandbox calls these fixed operations; the agent can only reach them through tools/ and the dispatcher.

## Operation path

~~~mermaid
flowchart LR
  Tool[SandboxTool] --> Host[DockerSandbox]
  Host --> Docker[fixed docker exec command]
  Docker --> Init[sandbox_init.py]
  Init --> FS[sandbox_fs.py]
  Init --> Runner[sandbox_runner.py]
  FS --> Workspace[paths under /workspace]
  Runner --> Workspace
  Paths[sandbox_paths.py] --> FS
  Paths --> Runner
~~~

## Files and responsibilities

- Dockerfile: builds a non-root Python image with a workspace and fixed helpers.
- sandbox_paths.py: normalizes paths and opens workspace entries without following unsafe symlinks outside the workspace.
- sandbox_fs.py: list/read/write JSON operations for workspace files.
- sandbox_runner.py: executes a bounded command in a validated workspace directory and returns bounded output.
- sandbox_init.py: removes the initial volume marker and keeps the episode container alive.

## Build and call

Build from the image directory as context:

~~~powershell
docker build -t open-posttraining-sandbox:stage7 -f environments/sandbox_image/Dockerfile environments/sandbox_image
~~~

The application normally starts it via environments/docker_sandbox.py and invokes it through tools/sandbox_tools.py. Do not call the image scripts from the host as if they were the Python package API.

The filesystem service uses a JSON request for write content and returns JSON results/errors over stdout; the host DockerSandbox supplies operation, path, and configured size limits. The command runner receives working directory, timeout, kill grace period, output limit, and command as container arguments. Exact argument construction is owned by DockerSandbox._container_args/_filesystem_call and should be reviewed there if changing the wire format.

## Security boundary and tests

All user workspace paths are intended to remain under /workspace. Files and output have configured byte limits; commands have a timeout and bounded output. Host code starts the container with additional CPU, memory, PID, tmpfs, and cleanup limits from configs/sandbox.json.

tests/test_docker_sandbox.py checks the host adapter and path-related behavior, with many Docker calls mocked. The opt-in live path requires Docker and the local image. Passing unit tests does not by itself prove operating-system or container escape resistance.
