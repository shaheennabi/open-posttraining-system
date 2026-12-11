# Tools: validated operations behind the action boundary

The tools package describes and adapts a small set of operations. A model-generated call is only a proposal: trusted application code checks the action, agent identity, permissions, registered implementation, and argument schema before execution.

## Call path

~~~mermaid
flowchart LR
  Grant[AgentSpec.tool_permissions] --> Filter[ToolRegistry.specs_for]
  Filter --> Runtime[AgentRuntime includes allowed schemas]
  Runtime --> Action[tool_call Action]
  Action --> Dispatch[ToolDispatcher.dispatch]
  Dispatch --> Identity[trusted identity and permission checks]
  Identity --> Schema[validate_arguments]
  Schema --> Adapter[SandboxTool or BrowserTool]
  Adapter --> World[episode-scoped sandbox or browser service]
  World --> Result[ToolResult]
~~~

The registry stores implementations and filters prompt-visible schemas. It is not the authorization boundary by itself. ToolDispatcher repeats the permission check before calling an implementation.

## Files and ownership

- [contracts.py](contracts.py): JSONValue, ToolSpec, ToolResult, ToolErrorKind, ToolExecutionError, Tool protocol, validation.
- [registry.py](registry.py): unique tool names, episode association, agent-filtered schemas.
- [dispatcher.py](dispatcher.py): action/provenance/permission/schema checks and execution.
- [sandbox.py](sandbox.py): Sandbox protocol and structured operation results.
- [sandbox_tools.py](sandbox_tools.py): file and command adapters.
- [browser_tools.py](browser_tools.py): browser-operation adapters over a scoped browser session.

## Manually dispatch a tool

~~~python
from tools.registry import ToolRegistry
from tools.dispatcher import ToolDispatcher

registry = ToolRegistry(episode_id="episode-001")
# Trusted setup code registers objects implementing .spec and .execute(arguments).
dispatcher = ToolDispatcher(registry)
# agent_spec comes from AgentRegistry; action is the AgentRuntime result.
schemas = registry.specs_for(agent_spec)
result = dispatcher.dispatch(agent_spec, action)
~~~

agent_spec must come from trusted registry/configuration. action must be an Action of type tool_call that belongs to that agent. dispatch returns ToolResult for execution success/failure. Invalid, unknown, unauthorized or mismatched calls raise ToolDispatchError.

## Public calls

| Call | Pass | Expect |
|---|---|---|
| ToolSpec(name, description, input_schema) | Name, description, JSON object schema | Frozen, validated declaration; to_dict() gives prompt-ready mapping. |
| validate_arguments(spec, arguments) | ToolSpec and argument Mapping | None on valid fields/types; ValueError for missing, unsupported, or extra fields. |
| ToolRegistry(episode_id=None) | Optional EpisodeID | Empty in-memory registry. |
| registry.register(tool) | Trusted object with spec and execute | None; duplicate name or invalid implementation is rejected. |
| registry.get(name), list_tools() | Name or no arguments | Tool / stable tuple; unknown name raises KeyError. |
| registry.specs_for(agent) | Trusted AgentSpec | Tuple of only the tools listed in agent.tool_permissions. |
| ToolDispatcher(registry).dispatch(agent, action) | AgentSpec and Action | ToolResult; contract or authorization problems raise ToolDispatchError. |
| initial_sandbox_tools(sandbox) | Sandbox implementation | Adapters for list_directory, read_file, write_file, execute_command. |
| browser_tools(session) | BrowserSession with browser_request(operation, arguments) | Adapters for navigate, inspect, click, fill, select, set_checked, and submit. |

A Tool implements spec: ToolSpec and execute(arguments: Mapping[str, JSONValue]) -> JSONValue. Sandbox implementations provide list_directory(path), read_file(path), write_file(path, content), and execute_command(command, working_directory=None).

## Exact operation arguments

The adapters publish these required JSON fields to the model. Extra fields are rejected by the schemas.

| Tool name | Required fields | Successful result shape |
|---|---|---|
| list_directory | path | Array of entries with name, path, is_file, is_directory, is_symlink, size_bytes. |
| read_file | path | Object containing UTF-8 text in content. |
| write_file | path, content | Object with path and bytes_written. |
| execute_command | command; optional working_directory | Object with exit_code, stdout, stderr. |
| browser_navigate | url | Object with current url and title; origin must be the Yojana Parivar portal. |
| browser_inspect | none | Object with url, title, visible page text, and current controls. |
| browser_click | element_id | Object with resulting url and title. |
| browser_fill | element_id, value | Object with resulting url and title. |
| browser_select | element_id, value | Object with resulting url and title. |
| browser_set_checked | element_id, checked | Object with resulting url and title. |
| browser_submit | element_id | Object with resulting url and title. |

For browser actions, element_id must come from the latest browser_inspect result. Navigation or mutation invalidates those short-lived IDs; inspect again before the next element action. execute_command requires only command in the schema, so working_directory may be omitted.

## Failure and safety boundary

ToolResult records tool name, success, output, and optional structured error. ToolResult.failed(...) constructs a failure. ToolExecutionError represents a safe operation-level failure; SandboxOperationError is the lower-level sandbox exception. A rejected permission is not an execution success. Never call execute directly using a model-supplied tool name, and never trust an agent ID from the action payload.

Tools are registered by an environment for each episode. Browser/file/command effects are synchronous. There is no async job queue, retry service, message notification service, or host-shell permission inferred from a tool schema.

## Tests

tests/test_tools.py and tests/test_browser_tools.py cover contracts, registry filtering, dispatch and browser adapters. tests/test_environment.py covers sandbox adapters. These do not prove live container isolation. No tests were run for this documentation update.


