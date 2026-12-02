# Notebooks: interactive exploration

This folder contains test.ipynb, an exploratory Jupyter notebook. It is not imported by production modules and is not a stable Python API.

## Open it

From the repository root, activate the project environment and launch Jupyter:

~~~powershell
uv run jupyter notebook notebooks/test.ipynb
~~~

If the Jupyter command is not installed in the active environment, install/configure a notebook frontend separately; pyproject.toml does not declare Jupyter as a project dependency. Execute the notebook from top to bottom after checking any local model path or device assumptions.

## How it relates to the system

A notebook can import code from models/ or other packages and inspect outputs interactively. Production agent turns do not depend on it. Kernel state persists between cells, so stale variables can make an out-of-order run look successful. Restart the kernel for a clean reproduction and record the checkpoint, config, Python/JAX device, and command/cell output that support a claim.

Move repeatable behavior checks into tests/ and reusable functions into a package module. Clear generated outputs or local paths that should not be committed. No notebook test runner is configured and no notebook was executed for this README update.
