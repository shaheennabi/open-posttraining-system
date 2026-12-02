# Environment configs: reserved location

Only .gitkeep is present here. There is no JSON/YAML configuration, schema, typed settings object, or loader that reads this directory.

Current environment configs remain direct children of configs/: sandbox.json, browser_sandbox.json, and fake_government_portal.json. Their consumers are documented in [the parent guide](../README.md). Dropping a config file in this placeholder will not affect runtime behavior because no code scans this path.

There is no callable or supported example to pass. If configuration is moved here, change the explicit consumer path and its tests in the same change. Decide whether environment selection is by path or declared environment ID; do not add implicit discovery without documenting how one config is selected.
