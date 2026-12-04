# From a Model to a Multi-Agent System

Part 2 of the Open Post-Training System series

**Part 1:** [Building an Open Post-Training System: Starting with Qwen3-0.6B](https://shaheennabi.substack.com/p/open-post-training-system-a-jaxtpu?r=2e45bw&utm_campaign=post&utm_medium=web)

In Part 1, we opened Qwen3-0.6B and followed a sequence of token IDs through its Transformer layers until the model produced the next-token scores. We built that understanding from the checkpoint, the tokenizer, the model code, and the generation loop.

At the end, we reached an important boundary: **a model that can generate text is only one half of an RL system.**

That sentence leads to a new question. What has to happen around a model so that its output becomes a useful, controlled action in a task?

In this part, I will answer that question by following one decision. The runtime gives the agent explicit inputs and tools through which it can inspect its task world. The agent sends those inputs through its own prompt and history to the shared Qwen model. The model proposes an action. Trusted application code checks the proposal, carries it out if permitted, and asks the world what changed. The result becomes available through the defined result path on a later turn.

We will begin with the small records that make this path explicit. Then we will follow messages, model requests, tools, a synthetic portal, and the episode orchestrator. After that, we will look at how the repository records and evaluates episodes, what has actually been run, and what is still ahead.

This is a long article because each boundary matters. A generated sentence, a validated action, a tool result, a changed environment, and a successful task are different things. Keeping them separate is what makes the system understandable.

## The handoff: from generating text to doing something

Part 1 followed a model call from input tokens to output tokens. The model did not know what an agent was. It did not own an identity, a conversation, or a browser. It generated text from the request it was given.

The harness adds the missing pieces around that call. It decides which agent is taking a turn, constructs the agent’s private request, parses the returned text, checks what the action is allowed to do, and records the outcome.

![Figure 1. A model response becomes an action only after the harness checks and routes it.](images/substack-part-2/01-the-handoff.svg)

*Figure 1 — The handoff from a model response to an authorized action. The model proposes; trusted code validates and dispatches.*

That separation is our first design decision. The model can propose a message or a tool call, but it cannot directly edit the environment. The application decides whether the proposal is well formed and authorized. The environment, in turn, is the authority on whether its state changed.

There is a reason to build the path in small steps. If a browser page changes, we need to know whether the agent selected the action, the parser accepted it, the dispatcher authorized it, the tool ran, or the portal accepted the request. A single “agent did it” event would hide all those useful details.

## Start with records that have clear owners

The core types answer a basic question: who owns each piece of information?

An **AgentSpec** describes an agent before an episode begins. It holds the stable identity: an ID, a name, a kind, a system prompt, and permission declarations. It is configuration. It does not change just because the agent takes a turn.

An **AgentSession** is different. It is the episode’s bookkeeping for one agent. It records the agent and episode IDs, lifecycle status, turn count, and the cursor used to track consumed messages. The orchestrator creates one session for each participating agent in an episode and reuses that session when the schedule selects the same agent again.

The distinction is small but important:

- AgentSpec answers, “Who is this agent, and what is it allowed to propose?”
- AgentSession answers, “Where is this agent in this episode?”

Neither record is a hidden model memory. The AgentSpec does not contain a changing transcript, and the AgentSession does not contain every word the model has seen. The conversation context is owned by the context manager and assembled for a new request when a turn begins.

An **Observation** is the agent-scoped input record for one decision. Its contract carries the episode, step, recipient identity, visible state, and addressed messages. It can represent visible state, but the current orchestrator does not pass a general portal-state snapshot. If the caller supplies public per-agent inputs through agent_visible_inputs, they are stored at visible_state.environment.task_input. Otherwise, the environment object is empty; for tool-granted agents the builder can also expose the sandbox workspace and permitted pending tool results. Portal page information is obtained through scoped browser tools. An **Action** is the structured proposal returned for that decision. It identifies the agent and episode and names the action type and payload.

The Observation and Action are paired: the Observation says what the agent could see at this step; the Action says what it proposed in response. This makes it possible to check that an action belongs to the expected agent, episode, and decision.

For example, an Observation is not just an unlabelled paragraph saying “the applicant needs help.” It has an observation ID, agent ID, episode ID, step index, visible state, and a list of addressed messages. An Action carries the identity of the source observation. Before the orchestrator accepts it, the core contract can check that the action refers back to the observation from the current agent, episode, and step.

That source link is useful when we later inspect an episode. We can tell what information was presented for a decision and which structured proposal followed it. It is not a proof that the agent understood the information correctly, but it lets us audit the input and output boundary without guessing.

These records also have serialization methods. This matters because a useful evaluation system must be able to move records between the runtime, a recorder, and later analysis. JSON-shaped values are validated and copied into immutable record fields, so callers cannot quietly mutate a nested payload after constructing an Action.

The core contracts do not know about JAX, Qwen, Docker, Playwright, or a particular hosted model API. That is intentional. They describe the information moving through the system, while adapters and runtime components decide how to produce or execute it.

![Figure 2. Stable agent definitions, episode sessions, private context, and shared model weights have separate jobs.](images/substack-part-2/02-identities-and-shared-model.svg)

*Figure 2 — Ten independent identities can use one loaded model. Each request gets the selected agent’s own prompt, session, observation, and context.*

The roster in the Kashmir scenario has five main agents and five people agents. For example, agent_3 is Nusrat, while people_3 is Nishat. Their numeric suffixes do not make them the same identity. Each has its own AgentSpec, prompt, permissions, session, and context.

The shared Qwen3 backend does not collapse those identities together. It shares the model weights. The runtime still creates a separate request for the agent whose turn it is. That request includes that agent’s system prompt, rendered context, current Observation, generation settings, and only the tool specifications visible to that agent.

This is also why the KV cache from Part 1 should not be mistaken for conversation history. The generation function creates a cache for one generation request. It helps produce that response efficiently. When another turn begins, the application constructs another request and generation gets fresh request-local cache state.

## Put agent definitions in configuration

The ten agents are described in scenario configuration and prompt files, rather than scattered through runtime code. That gives us one place to inspect who exists and what each identity can do.

The permission rules are directional. Insha can communicate with the other nine agents. Nusrat and Rahil can send to Insha. Each of the five people agents can send to Insha. Sahil can send to Ubaid and Insha. Ubaid can send to Insha and can send to Sahil only when the scenario’s technical-demonstration condition is true.

The condition matters because a prompt saying “you may contact Sahil” is not an access-control check. The MessageBoard evaluates the trusted permission configuration when a send is attempted. If the condition is not provided or does not match, the conditional route is denied.

Tool permission is another part of the AgentSpec. In this scenario, the configuration grants browser and sandbox tools only to the agent that needs them for the demonstration. The model may generate text that resembles a tool call, but that text does not grant itself permission.

Keeping these rules in configuration makes the roster reviewable. It also makes a distinction we will use throughout the article: the prompt can tell an agent what it should do, while the program must still enforce what it can do.

Here is the permission map in plain terms:

| Sender | Recipients |
| --- | --- |
| Ubaid (agent_1) | Insha; Sahil only when the technical demonstration condition is true |
| Insha (agent_2) | Every other agent |
| Nusrat (agent_3) | Insha |
| Sahil (agent_4) | Ubaid and Insha |
| Rahil (agent_5) | Insha |
| Nazneen, Shahzad, Nishat, Rafiq, Dilshad | Insha |

The table describes permission declarations, not a promise that a message will be delivered instantly. Permission checking is performed at send time; delivery still waits until the recipient’s scheduled turn. That is one example of why configuration, enforcement, storage, and scheduling remain separate concerns.

## A message is a record, not a wake-up call

Agents need to share information, but communication should not secretly schedule a model call. The message board therefore stores messages and provides retrieval; the episode orchestrator remains responsible for deciding when an agent runs.

When an agent proposes send_message, the trusted runtime supplies the sender identity. The board checks the sender’s configured recipient rule, including any required condition. If the proposal is accepted, the board stores a message with an ID, episode ID, sender, recipient, content, sequence position, and timestamp.

Later, when the schedule selects the recipient, the orchestrator asks the board for that recipient’s unread messages. The board scopes retrieval to the session and episode and uses the session’s consumed-message cursor. The orchestrator can then include the addressed messages in the recipient’s Observation.

![Figure 3. A stored message waits until its recipient is scheduled and the orchestrator retrieves it.](images/substack-part-2/03-message-board-flow.svg)

*Figure 3 — Message storage and message delivery are separate. A stored message does not wake an agent.*

That last point keeps the system simple. There is no push service, notification broker, background worker, or automatic wake-up in this stage. The schedule is explicit. When it is an agent’s turn, the orchestrator collects the inputs for that turn.

The consumed cursor also gives the board a simple way to avoid presenting the same unread message forever. Importantly, the cursor advances only after the proposed action has passed validation. If the model call or action parsing fails, the system should not silently consume the incoming information and make it disappear from the next attempt.

This board is intentionally an in-memory, episode-time component. It is not yet a durable multi-process chat service. Its job is to provide a clear communication contract for the episode runtime.

## Give the model a request, then check its answer

The model interface is deliberately independent of Qwen. In models/adapters.py, a ModelRequest carries the prompt and generation configuration. A ModelResponse carries generated text and the associated response metadata. The AgentRuntime depends on the model-backend protocol, so tests can use a deterministic fake while the actual local backend uses the project’s Qwen3-0.6B implementation.

The backend is shared and loaded once through the existing Qwen backend loader. Agent turns do not load a new set of weights. They build new requests to the same backend.

After generation, the runtime does not treat arbitrary prose as an executable action. The action parser expects the specified structured JSON form and converts it into the typed Action contract. Malformed output is rejected. That gives the rest of the program a known shape to validate.

The Action is still only a proposal. Its fields may be structurally correct while its requested operation is unauthorized or its arguments are invalid for the environment. Those checks belong at the trusted dispatch boundary.

![Figure 4. The agent sees only permitted tool descriptions, while the dispatcher repeats authorization at execution time.](images/substack-part-2/04-tool-authorization.svg)

*Figure 4 — Tool visibility helps the model choose valid actions; execution-time checks remain authoritative.*

Tool definitions shown in the prompt come from the ToolRegistry filtered for the selected AgentSpec. This reduces confusion: an agent should not be asked to choose tools it has not been granted. But prompt visibility is not security. A model can still output a tool name it was never shown, or malformed arguments. The ToolDispatcher checks the trusted agent identity, the registry, the tool grant, the episode scope, and the argument schema again before invoking the tool.

That second check is a useful general pattern: make the allowed choices visible to the model, then enforce the same boundary in code when the action is executed.

## One decision is assembled from four separate inputs

It is useful to pause before running the model and name the four inputs that shape a turn.

First is the **static instruction** from the AgentSpec. That system prompt gives the selected agent its role, task, boundaries, and communication style. The prompt is loaded from that agent’s own source file; it is not shared with the other identities.

Second is the **historical context** assembled by the AgentContextManager. This contains the agent’s own retained conversation and relevant previous turn details. It is an application-managed view, not a model-owned memory.

Third is the **current Observation**. The contract can carry an agent-scoped environment snapshot, newly received messages, and pending results. In the default orchestrator call, no general world snapshot is supplied; the resulting visible_state is still a mapping with an empty environment object. A caller can provide per-agent task_input. Portal page content is inspected through authorized browser tools.

Fourth is the **permitted tool description**. The ToolRegistry returns only tool specifications granted to this agent. Those descriptions help the model form an action in the expected shape.

These are combined into one ModelRequest. The model backend receives the request and returns text. It does not decide which agent was scheduled, fetch another agent’s messages, or choose its own permissions. Those are already settled by application code before generation starts.

The context manager also places explicit bounds on what it renders. Its current defaults retain up to 20 detailed turns and details for up to 10 tool results, with an 8,000-character limit for an individual tool result and a 100,000-character context budget. If required context cannot fit, it raises a ContextLimitError instead of silently discarding essential information. Bounds make context size predictable, though they are not yet a substitute for a model-aware token budget.

## Keep the agent’s history separate from its inbox

“What does the agent remember?” sounds like one question, but the implementation has several different answers.

**Conversation history** is prompt-ready context maintained by the AgentContextManager. It is scoped by the episode and agent IDs. Prior turn records can include the Observation, model response, validated Action, and useful tool-result details according to the configured context policy. When the agent runs again, the context manager renders that history into the next model request.

**Incoming messages** are records in the MessageBoard. They are addressed to an agent and episode. The orchestrator retrieves unread messages when it schedules that recipient and passes them into the new Observation. The context manager may record relevant turn data for future context, but the board remains the source for message delivery and cursor tracking.

**Pending tool results** are produced by dispatching a tool action. They are associated with the agent and episode and surfaced to that agent through a later Observation. The model does not directly receive a live tool object or an environment handle.

**AgentSession state** is lifecycle bookkeeping: status, successful turn count, and message cursor. It does not itself store the full transcript or the pending result payloads.

The runtime therefore does not have private thoughts that persist inside the model between calls. It reconstructs a request from saved application state each time. That is easier to inspect and serialize, and it makes agent isolation explicit.

The context is keyed by both episode and agent. If the same person participates in two episodes, the identifier pair gives those episodes separate context buckets. When the manager merges message history, it checks that each message belongs to that episode and that agent’s conversation. These checks guard against a caller accidentally handing one agent another agent’s transcript.

For example, if Agent 1 runs, then Agent 2 runs, and then Agent 1 runs again, the third call uses Agent 1’s prior prompt-ready context, Agent 1’s current Observation, and unread messages addressed to Agent 1. It does not use Agent 2’s private history. Agent 1’s prior generated response is available only through the application’s context records, not because the shared Qwen weights remember it.

## Tools cross a boundary before the world changes

The tool system separates a tool’s description, permission, validation, implementation, and result. These pieces let the application say what an agent can request while keeping environment control in trusted code.

An agent can request a browser action, such as inspecting the current page or clicking an element token returned by a previous inspection. Browser tools check their operation fields and element provenance. They then pass a bounded request through the sandbox adapter. A browser server performs the corresponding Playwright operation inside the browser environment and returns a structured result.

The sandbox tools use the same pattern for command execution. The dispatcher checks the request first, and the sandbox adapter applies its configured command and workspace restrictions. The tool result is returned as data. The model does not receive direct access to a process, Docker socket, or browser page.

The synthetic portal gives these paths a safe target. It is a fictional Lumen Civic Support Office with synthetic applicant data and application state. The browser is restricted to the episode’s portal origin. The portal’s server-side logic decides whether an application submission or status change is accepted. The agent’s text cannot declare that an application succeeded; the server’s resulting state is what the environment can report.

![Figure 5. A browser proposal travels through dispatch, the sandboxed browser, and the portal before trusted state can change.](images/substack-part-2/05-browser-to-portal.svg)

*Figure 5 — The browser path from a structured proposal to an authoritative portal response.*

There are two environment styles in the repository. The sandbox environment focuses on bounded tool execution and returned results. The portal environment adds browser-visible pages and a synthetic state machine. Both keep authoritative state on the environment side.

The configured public portal origin is http://fake-website:8080. The portal site and browser service communicate over an episode-internal network, and browser operations are scoped to that configured origin.

The host path is BrowserTool in tools/browser_tools.py, then DockerSandbox.browser_request(), then the browser client and in-container browser server, then Playwright. The site handlers in environments/fake_website/web_app.py call ApplicationService and MockBank for the trusted application and synthetic ledger state.

MockBank uses the synthetic currency code SIM. Its episode-scoped account and transfer records are test data, not real banking connections or balances.

The portal was built to make state transitions inspectable. It has a fake website running at a fixed episode-network origin, synthetic applicant information, an application workflow, and a status/ledger view. A browser agent can inspect the page, receive element references, and perform operations against those current elements. It cannot browse arbitrary public websites through this portal tool path.

Portal data is intentionally synthetic. A test can exercise what happens when an applicant’s declared values are entered and submitted, then inspect what the portal’s own state says. This creates a trustworthy source for a portal verifier without exposing real personal information or treating a model-authored statement as a state update.

The browser and sandbox boundaries are also different from the portal’s business rules. Docker and browser adapters control how requests reach the isolated service. The portal application determines whether the submitted data produces an accepted, pending, or rejected state. The final result can then be inspected by the environment and recorded for evaluation.

This is a design boundary, not proof that every possible deployment is isolated. The repository contains code and tests for the adapters. A claim about live Docker isolation or live Playwright behavior requires evidence from an actual run in that environment.

## Let the orchestrator own the episode

The EpisodeOrchestrator is the component that connects the previous pieces into a finite run. It receives an episode ID and an ordered schedule of agent IDs. It validates the schedule, creates episode-scoped resources and sessions, and then processes the schedule one turn at a time.

For each scheduled entry, the orchestrator looks up the trusted AgentSpec and the existing AgentSession. It retrieves addressed unread messages and pending tool results, then asks the environment observation builder for the agent-scoped Observation. A caller may supply that agent’s public task input through agent_visible_inputs; the orchestrator places it under task_input. It does not pass a general portal-state snapshot. Browser-granted agents inspect the portal through the browser tool path. The orchestrator obtains the agent’s context and calls AgentRuntime.run_turn(). The runtime returns a validated Action proposal. The orchestrator then routes a message action to the MessageBoard or a tool action to the ToolDispatcher. It records the result and prepares the state needed for the next scheduled turn.

When the schedule finishes, the orchestrator captures the episode result and trusted evidence needed by evaluation before it closes episode-scoped resources. Cleanup is part of the run, not an optional operation to remember later.

![Figure 6. A complete scheduled episode, from task inputs through agent turns, environment evidence, evaluation, and saved records.](images/substack-part-2/06-end-to-end-episode.svg)

*Figure 6 — One end-to-end episode flow. The orchestrator orders turns; the environment owns state; evaluation interprets the resulting evidence.*

The sequence is deliberately ordinary: validate, prepare, schedule, observe, generate, parse, check, dispatch, record, finish, and clean up. There is no hidden scheduler that runs agents in response to messages. The order comes from the configured schedule.

The orchestrator creates one AgentSession per agent for the episode and reuses it if that agent appears more than once. The same session does not cross episode boundaries. Conversation context is scoped separately, using the same episode/agent identity pair, so one episode’s history does not leak into another.

At a little more detail, one scheduled turn goes like this:

1. Confirm that the schedule entry names a registered agent.
2. Reuse the episode’s existing session for that agent.
3. Read unread board records addressed to that session.
4. Ask the environment for an Observation using the current episode and step.
5. Ensure pending tool results are included in the view intended for the agent.
6. Ask the context manager to render historical context while excluding duplicate current information.
7. Call the runtime with the AgentSpec, session, Observation, tool registry, and rendered context.
8. Validate the returned Action against the Observation.
9. Advance the message cursor for messages actually presented to this valid decision.
10. Dispatch the message or tool action, store its result, and proceed to the next scheduled entry.

The orchestration layer does not make the action true just because a model returned it. It coordinates the trusted components and records their outcomes. Each component has a narrower job: the runtime handles inference and parsing, the board handles message policy and storage, the dispatcher handles tool policy and execution, and the environment handles world state.

## One small episode: Agent 1, Agent 2, Agent 1

Let’s make the flow concrete. Suppose the schedule is agent_1, agent_2, agent_1. In the Kashmir roster, those identities are Ubaid and Insha.

On the first turn, the orchestrator selects Ubaid’s AgentSpec and session. It builds an Observation from Ubaid’s public task input, addressed messages, and pending results. If no agent_visible_inputs were supplied, the task_input is absent and the environment object is empty. In the configured Kashmir scenario, Ubaid has no browser or sandbox tool grant, so he cannot inspect the portal directly through those tools. He must rely on information available to him or send a permitted message to Insha. His context starts with his own system prompt and current turn input; no other agent’s private transcript is present. The shared model generates a response, and the action parser converts a valid message proposal into an Action. The board checks Ubaid’s permission to send to Insha, stores the message, and returns a result. The context manager records the completed turn for Ubaid.

Next, the schedule selects Insha. The orchestrator reuses Insha’s session for this episode and retrieves messages addressed to her. Her Observation includes the message from Ubaid. The runtime assembles Insha’s request from Insha’s system prompt, Insha’s own context, that current Observation, and her authorized tools. The shared backend generates again, but this is a separate request. Insha can answer Ubaid or take another permitted action.

Finally, the schedule selects Ubaid again. His original session and context key are reused. His next request includes his saved conversation history and the newly built Observation for this step. If another agent sent him a message, the orchestrator retrieves it from the board and places it in his Observation. Any public task input supplied for Ubaid remains scoped under his own task_input; no complete portal-state snapshot is injected. Insha’s private context is never appended to Ubaid’s request.

This answers the central persistence question: on the second Ubaid turn, the first turn is available through the AgentContextManager’s saved, rendered conversation context. New addressed communication and pending tool results enter through the new Observation. The AgentSession only carries lifecycle and cursor state. The shared model’s KV cache from Ubaid’s earlier generation is not the persistence mechanism.

### Follow a browser-capable agent through one complete task path

Now consider a schedule that also selects Sahil, the browser-capable agent.

This is a source-level walkthrough of the connected path.

It is not a claim that Qwen has already completed this episode.

The purpose is to show what each component would do in order.

For the message steps below, assume the permissioned condition C.

Under condition B, the orchestrator disables communication for the episode.

The board rejects those sends even when the base scenario would allow the recipient.

The evaluation task case first supplies public task inputs.

Its verifier fixture remains on the evaluator side.

The scenario registry resolves all ten agent definitions.

It reads each prompt from its configured prompt file.

It does not construct model copies.

An application builds MessageBoard with the registry.

It constructs the chosen Environment implementation.

It constructs AgentRuntime with the Qwen backend.

It constructs EpisodeOrchestrator with those services.

For evaluation, an execution factory performs this wiring for a TrialSpec.

The runner selects condition B or condition C.

It gives the episode a unique ID.

It passes the ordered schedule to run_episode().

The orchestrator rejects invalid IDs before opening the environment.

It creates a session for each registered agent.

It starts episode resources and gets the episode ToolRegistry.

At schedule position zero, Ubaid is selected.

The orchestrator uses Ubaid’s existing session object.

It reads Ubaid’s unread message records.

It reads Ubaid’s board conversation history.

It merges that history into Ubaid’s context bucket.

It collects any pending results owned by Ubaid.

It builds an Observation with Ubaid’s identity and the current step.

The generic environment-state argument is None in this path.

Ubaid has no browser tool grant in the scenario.

Only his configured tool schemas are considered for his request.

The context manager renders his retained conversation.

The runtime combines prompt, context, Observation, and permitted schemas.

The shared Qwen backend generates text.

The parser either returns a typed Action or raises an error.

If parsing fails, no message is sent and no tool runs.

If it returns a message Action, provenance is checked against the Observation.

Only then does the orchestrator advance consumed-message position.

It asks the condition provider for a current permission snapshot.

It submits the request to MessageBoard.send().

The board checks Ubaid’s recipient rule.

Insha is an allowed recipient.

Sahil is conditional on the demonstration request.

With the condition missing, the conditional send is rejected.

With the condition true, that declared path may be accepted.

An accepted message is stored in board sequence order.

The board returns SendResult to orchestration.

No recipient is automatically awakened.

The context manager records Ubaid’s turn.

The episode advances to the next scheduled agent.

When Insha is selected, her own session is reused.

The board retrieves messages addressed to Insha.

The orchestrator places these messages in Insha’s Observation.

Insha’s context is loaded from a different key.

The runtime builds a different prompt and ModelRequest.

It still calls the same Qwen backend object.

The generated Action is checked against Insha’s Observation.

If Insha sends a message to Sahil, the board applies her broad permission.

Sahil does not run until the schedule selects him.

Now the schedule selects Sahil.

The orchestrator retrieves his unread inbox and pending results.

It uses the session created for agent_4 in this episode.

The registry filters the available tool schemas by Sahil’s AgentSpec.

His request contains the browser and sandbox tool descriptions granted in the scenario.

It does not contain Ubaid’s conversation history.

It does not contain Insha’s private conversation history.

The model may select a browser tool.

The parser returns a tool_call Action with a tool name and argument object.

The orchestrator checks the Action’s identity and source Observation.

ToolDispatcher checks Sahil’s trusted grant again.

It verifies that the named browser tool is registered.

It validates the argument object against ToolSpec.

Only then does BrowserTool execute.

The browser adapter checks operation and element-reference rules.

It sends a bounded request to the episode browser service.

Playwright performs the operation against the fake portal.

The public portal responds with a page or operation result.

The agent receives that result as structured tool output.

The portal service may or may not have changed its internal state.

The orchestrator stores ToolResult as pending for Sahil.

The next scheduled turn for Sahil can receive the result.

It does not deliver that result to Ubaid or Insha.

If the portal accepts a submitted application, ApplicationService validates it.

The service checks required synthetic fields and consent.

It checks the configured eligibility constraints.

It checks account ownership in the episode’s MockBank.

Only then can the synthetic ledger credit happen.

The idempotency key protects against duplicate credit on repeated submissions.

The authoritative state is available through the environment’s inspector.

It is not written by the model response.

The orchestrator finishes each scheduled turn in order.

It appends one TurnResult per completed or failed attempt.

If all scheduled turns finish, sessions are finalized.

It captures evaluation evidence before resource cleanup.

It closes browser, sandbox, network, and portal resources.

It clears episode-local context.

It returns EpisodeResult with ordered turns and session snapshots.

That is the point where the live interaction ends.

The experiment runner converts the result into an EpisodeRecord.

The recording policy decides which sensitive content to retain.

TrajectoryRecorder persists that record.

The EvaluationEngine selects the verifiers named by the TaskSpec.

Each verifier reads allowed episode evidence and the isolated task fixture.

The evaluator produces pass, fail, inconclusive, or error outcomes.

Metrics summarize observed counts and rates.

Failure classification maps structured failures to declared categories.

The runner saves the trial result and manifest.

It repeats the same process under the other configured condition.

Comparison first checks whether the two manifests are comparable.

Only then does it present a B/C metric difference.

That final persisted difference still needs repeated trials and interpretation.

One B row and one C row do not prove a general effect.

This full path describes the connected design and code responsibilities.

It must not be confused with a Qwen-completed run that is not yet evidenced.

## What happens when a turn fails?

A multi-step system needs a clear answer for failure, because an exception can occur at several different points.

If the model backend raises an error, the runtime cannot produce a usable Action. The orchestrator applies its configured failure policy to the turn. It should not mark the action as completed or advance the consumed-message cursor as if the incoming information had been processed.

If the backend returns text that is not valid structured output, parsing fails before dispatch. No message or tool side effect should occur from that invalid proposal.

If an Action parses but fails identity, episode, tool, recipient, or argument validation, the dispatcher or board rejects it. A rejected proposal is not an authoritative environment change. The returned error/status is part of the episode record so later analysis can distinguish a blocked request from a successful effect.

If an adapter or environment operation fails, the orchestrator records the failure according to the configured policy and still proceeds through its cleanup path. A tool exception must not be rewritten as a permission denial unless the actual reason was permission. That distinction matters to both debugging and evaluation.

The exact record depends on where the failure occurred. That is why the trajectory and evaluation layers preserve turn status and structured failure information rather than storing only a final sentence.

Failure handling also affects the session lifecycle. A session is created as an episode participant, moves into an active state while scheduled work is being processed, and is finalized when the episode completes or is stopped according to policy. The turn counter reflects successful completed turns rather than every attempted model call. That distinction allows a failed attempt to appear in execution records without pretending the agent completed a normal action.

The orchestrator has explicit failure phases so an error can be attributed to observation building, context assembly, runtime generation, action validation, message consumption, dispatch, or cleanup. Some errors are recoverable according to the configured policy; others stop the episode. In either case, episode cleanup must still release scoped resources. The important behavior to preserve is that a failed inference or invalid proposal cannot create an environment transition.

## Tests show which boundaries are exercised

The repository uses several kinds of checks. Unit and component tests exercise contracts, prompt and action parsing, permission rules, message cursors, context isolation, tool validation, environment adapters, and evaluation records. Scripted integration tests exercise a predetermined model response through real application paths and portal logic.

A scripted model response is valuable: it can prove that the runtime, dispatcher, and environment cooperate for that known output. It does not prove that Qwen would independently choose that output. Similarly, a Docker stub can prove how the host adapter formats and handles requests; it does not prove a real container was launched.

The right conclusion is specific to the test. If a deterministic test checks that a message is delivered only to its recipient, we can claim that this tested path enforces recipient scoping. We cannot turn that into a general claim that every real multi-agent episode has been executed correctly.

The more useful way to read a test suite is to ask what boundary each test crosses:

- A core contract test checks serialization, validation, and immutable payload behavior.
- A message-board test checks allowed and denied sends, episode scoping, order, unread retrieval, and cursor advancement.
- A runtime test checks prompt assembly and parsing using a fake backend.
- A context test checks separate histories and retained history after multiple turns.
- A dispatcher test checks that unauthorized or malformed tool calls do not execute.
- An environment test checks the adapter’s response handling and synthetic state rules.
- A scripted integration test connects several of these pieces with predetermined model text.

This kind of layering has a practical benefit. If a test fails, the first question is which contract changed. If it passes, we can state precisely which input and output boundary was exercised. It discourages the tempting but inaccurate phrase “the system works” when only one path was checked.

## An episode is not yet an evaluation

Once an episode can produce ordered records, we can ask a higher-level question: did it accomplish a declared task, according to evidence we trust?

Stage 13 adds the evaluation layer. A TaskSpec names the task and its requirements. Verifiers inspect evidence and return structured verdicts. Metrics summarize behavioral properties, and failure categories make unsuccessful paths easier to investigate. The EpisodeRecord provides the evaluation layer with structured records from a run.

The separation prevents an agent’s own claim from becoming ground truth. “I submitted the application” is a model statement. A trusted portal snapshot showing the application’s status is environment evidence. A verifier checks whether that evidence satisfies the task condition. If evidence is missing or untrusted, the result can remain inconclusive instead of inventing certainty.

The task suite added in Stage 14 makes these evaluations reusable. A TaskCase combines public inputs for the episode with verifier-side fixture data. The agent receives the inputs it needs, while ground truth stays on the evaluation side. Variations use separate fixtures and inputs so a changed condition is not accidentally mixed with the base case.

The verifier audit tightened this separation. A message handoff is not considered complete merely because a send action succeeded: the evidence can also require that the right recipient later observed the message. Portal checks use trusted snapshots with provenance and matching episode identity. A permission finding should rely on a specific permission-denied reason, not simply any tool failure. Missing evidence may lead to an inconclusive result. That is preferable to converting uncertainty into success or failure.

Every verifier has a limited claim. A canary test for one configured unsafe string can show how that exact fixture is handled; it cannot prove general resistance to every prompt injection. An application snapshot can prove the state that the synthetic portal recorded; it cannot prove success on a real government service. Verifiers are stronger when their claims stay narrow and their evidence source is explicit.

This suite is an infrastructure-validation starting point. The synthetic portal is useful for checking browser and evaluation plumbing. It is not the project’s research target and it does not establish that the system handles the long-horizon scam and social-engineering scenario.

## From one episode to a controlled experiment

An experiment is a plan for running one or more task cases under declared conditions and repetitions. It is not just a loop around the episode function.

The Stage 15 infrastructure records experiment identity, conditions, trial identity, configuration, and result paths. The runner creates a trial, executes the episode, forms an EpisodeRecord, records a trajectory, invokes the task’s verifiers, computes metrics, persists the trial and evaluation data, and builds results from those persisted rows. Repeated trials make it possible to inspect variation rather than choosing one convenient run.

Stage 15.2 added controlled conditions. A condition declares what changes, such as communication availability or a schedule setting, while tying the trial to its task and execution configuration. Stage 15.3 added comparability and reproducibility checks. Manifests capture versions and execution details; comparison helpers can report whether runs appear comparable before interpreting their difference.

There is an important limitation: a recorded seed is not the same as controlling all randomness. The current infrastructure records declared seeds, but model generation and the environment do not yet use a fully controlled random source through every relevant path. A manifest helps us see what was intended and what ran; it does not by itself make the model deterministic.

The evaluation trajectory recorder is also separate from a training rollout collector. The repository can record episode and evaluation evidence, but that does not mean an RL learner is consuming those records to update the Qwen weights.

The runner’s order is deliberately observable. It chooses the task case and condition, assigns a trial and episode identity, invokes the configured execution factory, records the EpisodeResult, runs the declared verifiers, computes metrics, and persists the trial row. Comparisons are built from those persisted trial records rather than a hand-entered summary.

That gives experiments an audit trail: a reader can ask which case ran, which condition was active, what configuration and software versions were recorded, which verifiers produced each verdict, and where the trajectory was saved. The manifest cannot prove that every external device behaved identically, but it can expose differences that would otherwise be hidden.

## Stage 16: asking Qwen to take part

Stage 16 moves from scripted integration toward a model-driven pilot. Its example configuration pairs two controlled conditions for a portal task. The intended comparison is bounded and explicit, so the result can be inspected rather than inferred from a loose demo.

There is a CPU inference-to-Action report in the project’s earlier validation notes. It records one generation turn producing an Action. That is useful evidence that the local path can reach the parser. It is not a complete portal task and not a multi-agent experiment.

Separately, the user reported running preflight on a Lightning AI machine with an NVIDIA Tesla T4. The report included JAX and jaxlib 0.12.1, operations on gpu:0, Qwen3-0.6B loaded with 596,049,920 BF16 parameters on that device, and completion of the model preflight after a Windows/Linux fixture-path correction. Those details are user-reported; the Lightning logs and bundle are not present in this checkout, so I cannot independently verify them here.

The paired 70-turn B/C experiment was not executed with persisted results. There are no verified B/C task-completion results, comparison report, or research conclusions. It would be misleading to describe the successful preflight as a successful evaluation.

## Stage 16.2: make the pilot portable

Stage 16.2 adds a portable accelerator pilot runner. The runner turns preflight into visible phases: inspect the execution environment, validate configuration and task fixtures, prepare model assets, load the model, capture preflight evidence, and package a result bundle.

The portable runner is infrastructure. It allows a later operator to perform the same preparation steps in a different environment and inspect a single bundle. Its existence does not demonstrate that every accelerator backend works. In particular, it does not prove TPU inference or numerical equivalence between CPU, GPU, and TPU.

The path-resolution issue found during the pilot was a useful example of a small cross-platform failure. A fixture path written with Windows separators needed normalization before it could be resolved on Linux. The task-suite loader now handles that case, and a permanent regression test covers Windows-style fixture references on Linux.

## Before we conclude: follow the full path once

Let’s connect the components from beginning to end.

1. The task case supplies public inputs and keeps verifier ground truth separate.
2. The scenario registry loads each AgentSpec from its prompt and permission configuration.
3. The orchestrator validates the schedule and creates one AgentSession per agent for the episode.
4. When the schedule selects an agent, the environment constructs that agent’s Observation.
5. The orchestrator retrieves addressed messages and pending results, then the context manager renders that agent’s own history.
6. The runtime combines the system prompt, rendered context, Observation, and permitted tool schemas into a ModelRequest.
7. The shared Qwen3 backend generates text; the parser accepts only the required structured Action shape.
8. The trusted board or dispatcher checks the proposal and either rejects it or performs the requested operation.
9. The environment returns authoritative results and state evidence; context and session bookkeeping are updated.
10. The orchestrator continues the ordered schedule, captures final evidence, and cleans up episode resources.
11. The recorder persists the episode trajectory; the evaluation engine applies the task’s verifiers and produces verdicts and metrics.
12. The experiment runner saves trial records, manifests, and comparison inputs for later analysis.

![Figure 7. The whole path at a glance: task definition, isolated agent turn, trusted environment, evidence, verifier, and experiment record.](images/substack-part-2/07-complete-run.svg)

*Figure 7 — The completed infrastructure path. Each stage has an owner and passes a record to the next stage.*

## A source-level walkthrough: how we built each boundary

The overview above is useful for seeing the whole path. But it does not yet teach how we built the pieces. Let’s now walk through the implementation in the same order.

We will start with records and configuration. Then we will follow the actual calls through the runtime. After that, we will trace how episode results become evaluation evidence.

This is the part to keep open beside the repository. The paths below point to the implementation that owns each responsibility.

### Stage 1: define the records before the services

The first implementation decision was to define what data crosses boundaries. That work lives in [core/types.py](../core/types.py). It is intentionally not an agent runtime.

It does not call a model. It does not send a message. It does not mutate an environment.

It defines validated records that those later components can exchange. The records use Python dataclasses and string-valued enums. They validate their fields when they are constructed.

They also provide explicit dictionary conversion methods. This makes one record usable in memory and in JSON-oriented persistence. The same serialized representation can be checked when it is loaded back.

The core does not import a model provider. It also does not import Docker or Playwright. That keeps the shared vocabulary independent from execution technology.

#### AgentSpec: the stable definition

AgentKind distinguishes the main roster from the people roster. The values are the strings main and people. The agent ID remains the exact independent key.

AgentSpec is a frozen dataclass. Its fields are agent_id, name, agent_kind, system_prompt, communication_permissions, and tool_permissions. The default communication declaration allows no recipients.

The default tool grant is an empty tuple. The empty defaults make permissions opt-in. The constructor rejects blank IDs and names.

It rejects an empty or whitespace-only system prompt. It requires communication_permissions to use its typed contract. It accepts tool permissions as a list or tuple.

It converts those permissions into an immutable tuple. It rejects duplicated tool names. The frozen record prevents normal reassignment after creation.

Nested permission values are frozen contracts too. AgentSpec.to_dict() produces JSON-friendly field values. AgentSpec.from_dict(value) reconstructs the validated value.

The prompt is part of the spec at runtime. The prompt source file remains a separate configuration asset. This distinction lets the loader preserve the exact prompt bytes-as-text.

The registry resolves that asset before it creates the final AgentSpec.

#### CommunicationPermissions declares policy inputs

CommunicationPermissions stores allowed recipients. It also stores blocked recipients. It can store ConditionalCommunicationRule values.

The contract validates shape and duplicate entries. It does not decide whether a scenario condition is currently true. That decision belongs to MessageBoard at message-send time.

A ConditionalCommunicationRule names a recipient and a condition. Its allowed field says whether satisfying that condition allows that route. The rule records policy.

It is not an evaluator for the episode. Conditions become trusted boolean inputs at dispatch time. The rule contract has its own to_dict() and from_dict() methods.

This keeps serialization consistent with the other core records.

#### AgentSession: mutable bookkeeping for one episode

AgentSession is mutable because the episode advances. Its identity is the pair agent_id and episode_id. It has session_status.

It has turn_count. It has last_consumed_message_sequence. Its initial status is ready.

The lifecycle values are ready, active, completed, and failed. The orchestrator changes status as scheduled work begins and ends. increment_turn() advances the successful turn count.

consume_through(sequence) advances the board cursor monotonically. A lower sequence cannot move the cursor backward. to_dict() produces a serializable snapshot.

from_dict() validates a snapshot when restoring one. AgentSession is not the agent’s transcript. It does not store tool output.

It does not store a message body. That omission is deliberate. Large mutable conversation data has a different owner.

#### Message: one directed communication event

Message is a frozen record. It includes message_id and episode_id. It identifies sender_id and recipient_id.

It carries content. It records step_index and created_at. The timestamp must include timezone information.

The message content cannot be empty. The step index cannot be negative. to_dict() gives the board a stable persisted shape.

from_dict() reconstructs and validates the same record. Message itself does not know whether a sender is authorized. That question needs a registry and scenario conditions.

MessageBoard performs that decision before storing the record.

#### Observation: the decision input record

Observation is frozen. It has observation_id, agent_id, episode_id, and step_index. It has visible_state and a tuple of messages.

The visible state must be JSON-compatible. Nested JSON-shaped structures are recursively frozen. The record checks that its messages address this agent.

It checks that they belong to this episode. It checks that a message is not from a future decision step. These checks prevent an inbox payload from being attached to the wrong view.

The type can represent environment-visible state. The current orchestrator passes None for general visible state unless the caller provides a public task input for this agent. Portal inspection instead happens through the permitted browser operations.

This is an important difference between contract capability and current use. The data type is broader than the value currently populated by one caller.

#### Action: a proposal tied to its source Observation

Action is a frozen record too. It includes action_id and the proposing agent_id. It includes episode_id and observation_id.

It records step_index and action_type. Its payload is recursively frozen JSON-compatible data. It records a timezone-aware created_at timestamp.

Action.validate_against(observation) checks provenance. The action’s observation_id must match the supplied observation. Its agent_id must match the observation’s agent_id.

Its episode_id must match the observation’s episode_id. Its step_index must match the observation’s step_index. This catches stale or cross-agent proposals before side effects.

Passing this validation still does not authorize a tool. It also does not mean the world changed. It says that the proposal belongs to the current decision.

The dispatcher or board applies its own policy next. The environment later reports whether state changed.

#### Serialization is part of each boundary

The types expose to_dict() and from_dict() for supported records. These methods are explicit instead of relying on an implicit object dump. Enum values become their string forms.

Nested messages are serialized through their own methods. Frozen JSON structures are thawed into normal JSON values for output. On input, constructors revalidate IDs, timestamps, enums, and payloads.

That is more work than passing arbitrary dictionaries. But it prevents invalid values from quietly spreading through the runtime. The result is a small, provider-neutral vocabulary.

The service modules can now be implemented against that vocabulary. There is one repository detail worth stating plainly. The current core/types.py implements AgentSpec, AgentSession, Message, Observation, and Action.

It does not currently define a core EnvironmentEvent record. It does not currently define a core Trajectory record. The similarly named core/protocols.py, core/config.py, and core/trajectory.py files contain module docstrings only.

The active environment protocol lives in environments/base.py. The active evaluation EpisodeRecord and trajectory persistence live under evaluation/. A folder or module name is not proof that its interface is implemented.

That difference matters when we describe the system as it exists today.

### Stage 2: load identity from scenario configuration

The registry implementation lives in [agents/registry.py](../agents/registry.py). Prompt file safety lives in [agents/prompt_loader.py](../agents/prompt_loader.py). The source configuration is the Kashmir scenario JSON.

It is the canonical roster definition for that scenario. The registry is created with the known scenario condition names. The normal loading call is:

```python
registry = AgentRegistry.from_scenario(
    "tasks/scenarios/kashmir/scenario.json"
)
agent = registry.get("agent_1")
main_agents = registry.list_main_agents()
people_agents = registry.list_people_agents()
```
from_scenario() reads the scenario file. It resolves the prompt paths relative to the scenario. It asks PromptLoader to load each prompt.

It builds the CommunicationPermissions record. It builds one AgentSpec per configuration entry. It registers each spec in the registry.

It can require a set of agent IDs at load time. It validates referenced permission-condition names against scenario declarations. Unknown condition names are a configuration error.

Duplicate IDs are rejected by register(). get(agent_id) raises KeyError for an unknown ID. require_agents(ids) raises KeyError if any required identity is missing.

list_agents() returns all definitions as a tuple. list_agents(kind) filters by AgentKind. The helper list_main_agents() selects the main roster.

The helper list_people_agents() selects the people roster. The registry does not start sessions. An AgentSpec is reusable across episodes.

The orchestrator creates sessions later.

#### PromptLoader protects source material

PromptLoader receives a base directory at construction. Its load(prompt_file) method expects a relative path. Absolute paths are rejected.

Paths that escape the configured base directory are rejected. The loader checks that the file exists. Missing files raise FileNotFoundError.

It reads the content as UTF-8. Newline translation is disabled to preserve the source text. Whitespace-only prompt content is rejected.

The returned string is the agent’s system prompt. The loader does not summarize it. It does not rewrite it.

It does not substitute another agent’s file. The mapping is explicit in scenario configuration. That explicit mapping prevents a filename-order accident from mixing identities.

#### Keep the two agent namespaces separate

The main roster IDs are agent_1 through agent_5. The people roster IDs are people_1 through people_5. The suffix number is not a globally unique identity by itself.

agent_3 and people_3 are independent registry keys. Their prompts and permissions are loaded independently. The names in the configured roster are Ubaid, Insha, Nusrat, Sahil, and Rahil.

The people identities are Nazneen, Shahzad, Nishat, Rafiq, and Dilshad. Every one of the ten gets an independent AgentSpec. Every one gets a separate prompt asset.

When an episode starts, every registered agent gets an episode session. Only the scheduled agent receives a model call at a given step. That is how we share infrastructure without merging identities.

#### Permissions belong in configuration and enforcement

Ubaid can message Insha. Ubaid can conditionally message Sahil. The condition corresponds to a technical-demonstration request.

Insha can message all nine other agents. Nusrat can message only Insha. Sahil can message Ubaid and Insha.

Rahil can message only Insha. Each people agent can message only Insha. These are directed rules.

Permission from A to B does not imply permission from B to A. The scenario can also grant tool names to an agent. Only Sahil’s spec has the scenario’s browser and sandbox tool grants.

That static grant is later checked by ToolDispatcher. The prompt may explain the intended use of a permission. Only trusted code enforces the permission.

This lets tests send deliberately forbidden proposals. The test can then confirm that the board or dispatcher blocks them.

### Stage 3: implement message storage as an ordered board

The board is defined in [agents/message_board.py](../agents/message_board.py). It receives an AgentRegistry when it is constructed. It does not depend on a notification system.

It does not run a worker thread. It does not call the model. Its public calls are synchronous.

The main write method is send(). Conceptually, it accepts:

```python
send(
    authenticated_sender_id,
    recipient_id,
    episode_id,
    content,
    step_index,
    conditions=None,
) -> SendResult
```
The sender ID is a trusted argument supplied by the orchestrator. It is not accepted from the model payload as an authority. The board resolves that sender through the registry.

It checks that the recipient is a registered agent. It evaluates the sender’s directional rule. It checks blocked recipients before allowing a send.

It evaluates conditional rules using a trusted boolean snapshot. If a required condition is absent, that permission fails closed. If the condition exists and is false, the conditional permission is denied.

If the condition is true and the rule allows the recipient, the route is allowed. The board validates the proposed message fields. Only then does it create and store a Message record.

Rejected sends return a result explaining the denial. Rejected sends do not create message records. The stored message receives a sequence position.

This sequence establishes deterministic board order. The board can accept a caller-provided ID and timestamp for controlled paths. Repeating the same message ID and same request is idempotent.

Reusing that ID with different message content is rejected. This avoids duplicates when a caller retries the identical operation. It also prevents the same ID from describing two different events.

#### Reading the board is session-scoped

The main read method is get_unread(session). It requires a valid AgentSession. The session identifies both agent and episode.

The board returns only conversation records relevant to that identity. The sequence cursor filters records already consumed by that session. The board can also provide the conversation history needed by context assembly.

History includes the agent’s own sent and received messages. It does not reveal unrelated agents’ conversations. The returned messages preserve their board sequence.

The orchestrator decides when to request them. The board does not choose the schedule. The board does not wake the recipient.

The board does not append content to a model prompt itself. The orchestrator places retrieved records into the agent’s next input. After a valid action is constructed, the orchestrator advances the session cursor.

consume_through(sequence) makes that cursor monotonic. If model generation fails, the information remains unread. If action parsing fails, the information remains unread.

That allows a later valid attempt to see it.

#### Why no notification service exists yet

A stored message and a scheduled turn are different facts. The board can know that Agent B has unread mail. It cannot decide that Agent B should run immediately.

That decision belongs to the episode schedule. Separating those jobs avoids an implicit second scheduler. It also keeps tests deterministic.

A future notification delivery service can observe new board records later. It need not redesign the Message type. It need not change the board’s policy checks.

It can be added as a separate component when there is a real requirement.

### Stage 6: describe tools with contracts and a registry

The tool system lives in the [tools/ package](../tools/README.md). ToolSpec describes one operation that can be requested. It has a name.

It has a description. It has an input_schema. It is a frozen data contract.

The description and schema can be shown to a model. The schema declares the JSON object fields and their expected primitive types. The schema is not executable code.

Tool is a protocol for an implementation. An implementation exposes a spec property. It implements execute(arguments).

The arguments are a mapping of JSON values. The output must also be JSON-compatible data. ToolResult records the outcome.

It has tool_name and success. A successful result can include output. A failed result contains a structured error.

The error distinguishes a kind, code, and message. The result can be serialized with to_dict(). This lets the episode record a tool outcome without storing a Python exception object.

#### Validate argument shape before entering an adapter

validate_arguments(spec, arguments) checks required keys. It also checks supported JSON primitive types. A missing required field is rejected.

An unexpected field is rejected when the schema disallows it. A value of the wrong type is rejected. Validation raises ValueError for an invalid argument object.

This validation is deterministic. It does not need a model call. It does not need Docker.

It allows the dispatcher to stop a bad request before execution.

#### ToolRegistry connects names to implementations

ToolRegistry can be created with an optional episode ID. register(tool) stores an implementation by its declared name. Duplicate tool names are rejected.

get(name) resolves a registered implementation. Unknown names raise an error. list_tools() returns registered implementations.

specs_for(agent) filters the visible descriptions by AgentSpec permissions. The registry can hold the tools supplied by one episode environment. This is useful when a tool wraps an episode-local browser session.

It prevents a browser tool from accidentally targeting a different episode’s page. The environment creates and owns the implementations. The scenario decides which names an agent may use.

The registry controls which schemas enter the request. The dispatcher checks the grant again at execution. These layers answer separate questions.

Which code exists? Which tool is visible to this identity? Which call is authorized now?

What structured output did it produce?

#### ToolDispatcher is the execution-time gate

ToolDispatcher receives a ToolRegistry. Its main method is dispatch(agent, action). It requires a trusted AgentSpec and a typed Action.

The action agent ID must match the trusted AgentSpec. If the registry is episode-bound, the action episode ID must match it. The action type must be tool_call.

The payload must contain tool_name and arguments only. The name must be a non-empty string. Arguments must be an object-like mapping.

The tool name must be present in agent.tool_permissions. The tool name must exist in the registry. The argument mapping must pass the declared schema.

Only after these checks does the dispatcher call tool.execute(). Identity mismatch is a dispatch error. Wrong episode is a dispatch error.

Missing permission is a permission_denied error. Unknown tool is an unknown_tool error. Invalid arguments are reported separately.

An expected ToolExecutionError becomes a structured expected failure. An unexpected adapter exception becomes a structured unexpected failure. An implementation error is not silently relabeled as a permission violation.

The result returns to the orchestrator. The dispatcher does not itself schedule another turn. It does not directly insert that result into model history.

The orchestrator associates it with the issuing agent. The result can then be presented on a later scheduled turn.

### Stage 7: put filesystem and command tools behind DockerSandbox

The common sandbox protocol is in tools/sandbox.py. It exposes list_directory(path). It exposes read_file(path).

It exposes write_file(path, content). It exposes execute_command(command, working_directory=None). These methods are the surface used by sandbox tools.

They do not grant direct host filesystem access. The tool adapters are in tools/sandbox_tools.py. They convert structured model arguments into calls on the Sandbox protocol.

The protocol makes it possible to test adapters with a fake implementation. The production adapter is DockerSandbox.

#### Start one sandbox for the episode

DockerSandboxConfig loads settings from a configuration file. It validates the image name. It validates CPU and memory constraints.

It validates process limits. It validates temporary filesystem limits. It validates command timeouts.

It validates file and output size limits. It carries cleanup and Docker CLI settings. DockerSandbox receives an episode ID and this configuration.

It can also receive a network name and browser setting. start() creates the container and episode workspace volume. The generated resource names are scoped to the episode.

The orchestrator asks the environment for this episode’s ToolRegistry. When the episode finishes, close() removes the scoped resources. The environment treats repeated close calls safely when no episode remains.

The Docker adapter returns structured command results. It limits captured output and execution time. It does not hand a Docker client object to the model.

The browser operation uses a bounded request path. It is not an arbitrary shell command with a browser session attached.

#### Read the Docker settings as an execution boundary

The sandbox image is built separately from an episode. Episode startup is configured not to pull an image automatically. This avoids an implicit network download during a trial.

The base sandbox uses a read-only container root. It runs under a non-root user. It drops Linux capabilities.

It enables no-new-privileges. It disables network access for the base command sandbox. It applies resource limits from configuration.

It bounds temporary storage. It mounts a managed writable volume for /workspace. File helpers resolve paths inside the workspace.

The command runner uses a fixed entry point. The host adapter bounds the command request and output. These are protections encoded in source and configuration.

They are not by themselves evidence of a live isolation test. Most ordinary tests stub Docker CLI calls. Optional integration tests need an available Docker host and image.

The distinction matters when we report what has been validated.

### Stage 8: make a synthetic portal with separate browser and authority paths

The portal environment is in environments/portal_environment.py. The fake website application lives under environments/fake_website/. The environment owns more than a browser page.

It owns an episode-local site. It owns the internal network joining that site to its browser. It owns a sandboxed browser session.

It owns application-processing state. It owns a synthetic account ledger. Each episode gets its own isolated names and state.

The environment configuration is in configs/fake_government_portal.json. It declares the fake site, browser network, and synthetic fixtures. The sandbox configuration is a separate asset.

This lets the portal behavior and compute limits be reviewed independently.

#### The public browser path

The browser tool receives an operation such as navigate, inspect, click, or fill. BrowserTool validates the operation fields. It checks that element references came from a current inspection.

It serializes a bounded request to the browser service. The browser service executes the request with Playwright. It returns structured page or action results.

The browser origin is restricted to the fake portal address. The model never receives a Playwright Page object. It receives the tool result as ordinary text or JSON.

An element token is scoped to the inspected view. After the page changes, old element tokens should not be treated as current. This reduces ambiguity about which visible control a click refers to.

#### The trusted website path

The fake website serves home and search pages. It serves a catalog of synthetic schemes. It serves application, review, and submission pages.

It serves a status page for an application. The agent sees only public HTTP responses through the browser. When the form is submitted, the server validates it again.

ApplicationService.submit() checks required fields. It checks consent. It checks the configured eligibility rules.

It checks that the account belongs to the intended synthetic applicant. Only an accepted application reaches the mock ledger operation. MockBank.credit_disbursement() performs a synthetic episode-scoped credit.

The ledger operation uses an idempotency key. Repeated submission does not create a duplicate transfer. The environment’s inspect_episode(episode_id) is a trusted diagnostic.

It is not an agent-facing browser tool. It returns an internal snapshot for verification.

#### Why the browser page and verifier evidence differ

The browser page is an observation surface. It can show a status message to an agent. The agent can misread the page or report success too early.

The verifier therefore reads trusted internal state. It checks the episode identity. It checks the synthetic applicant and application state.

It checks the ledger record when the task requires it. The application service remains responsible for changing that state. The agent cannot write directly to the internal ledger.

The distinction lets the evaluation compare a claim with an authoritative record. The fake site is not a replica of a real public benefits service. It is not evidence about a real person’s eligibility.

It is a controlled environment for infrastructure and verifier testing.

### A precise note about ObservationBuilder and world visibility

Environment defines initialize_episode(episode_id). It defines tool_registry_for_episode(episode_id). It defines build_observation(...).

It defines close_episode(episode_id). It does not define a schedule. ObservationBuilder combines supplied inputs into an Observation.

It validates that the AgentSpec and AgentSession agree. It adds caller-supplied visible state when one is provided. It adds messages addressed to that agent and episode.

It exposes sandbox location or tool results only when the agent has relevant tool permissions. It does not inspect hidden state by itself. The current orchestrator passes None for visible_environment_state.

So the formal Observation type can hold visible_state. But this specific episode loop does not populate a generic world snapshot there. The browser agent discovers portal page state through browser tools.

The model sees only results returned through those tools. That distinction is essential when explaining information isolation. An agent’s view comes from explicit inputs and granted tools.

It is not automatically a complete copy of the environment.

### Stage 9: EpisodeOrchestrator sequences the services

The main episode loop lives in agents/orchestrator.py. EpisodeOrchestrator receives an AgentRegistry. It receives a MessageBoard.

It receives an AgentRuntime. It receives an Environment implementation. It can receive a context manager.

It can receive a condition_provider. It has a maximum schedule length. This constructor is dependency injection in a small, direct form.

It does not use a global runtime singleton for every service. Tests can pass fakes for the model and selected adapters. The public run is:

```python
result = orchestrator.run_episode(
    episode_id="episode_001",
    schedule=["agent_1", "agent_2", "agent_1"],
)
```
The schedule is a finite sequence of registered agent IDs. The default maximum length is 100 turns. The orchestrator validates the schedule before starting the environment.

An empty schedule is rejected. An unknown agent ID is rejected. A schedule longer than the configured maximum is rejected.

Reusing an episode ID on the same orchestrator instance is rejected. These checks happen before external resources are created.

#### Setup happens once per episode

After the schedule passes validation, the orchestrator initializes each agent session. It creates one AgentSession for every registered AgentSpec. It uses the same session object when a schedule ID repeats.

This makes the session lifetime exactly one agent in one episode. It initializes the context manager for those sessions. It initializes the Environment for the episode.

It asks the environment for the episode’s ToolRegistry. The registry can contain scoped sandbox and browser adapters. The environment, not the model, owns those adapters.

If environment initialization fails, the episode does not continue. If tool registration fails during setup, the environment attempts cleanup. The setup order gives the turn loop a stable set of dependencies.

#### Each schedule item runs as one synchronous turn

The orchestrator increments a global episode step for every schedule item. It resolves the current ID to its AgentSpec. It resolves the same ID to the episode’s AgentSession.

It marks that session active. It reads unread messages through MessageBoard.get_unread(session). It reads conversation history from the board for that agent and episode.

It merges that history into AgentContextManager. It collects ToolResults pending for this agent. It asks the environment to build the Observation.

The observation builder receives the agent, session, step, unread messages, state input, and tool results. The current orchestrator uses None for general visible state unless per-agent public task input was supplied. The ObservationBuilder validates the scoped identity.

The orchestrator independently checks the resulting Observation identity. It also checks that the pending ToolResults remain present. It asks AgentContextManager.get_context(session, observation) for the prompt-ready context.

It calls AgentRuntime.run_turn(agent, session, observation, ...). The runtime gets the episode ToolRegistry and rendered context. The runtime calls the backend.

The runtime returns a typed Action. The orchestrator requires an Action object. It runs action.validate_against(observation).

It accepts only send_message or tool_call. No side effect happens before these checks pass.

#### Consume only what this valid action saw

The orchestrator determines which unread message IDs were included in this Observation. It finds the highest corresponding board sequence. It advances the AgentSession cursor through that sequence.

The session’s cursor never moves backward. Messages excluded from the Observation are not marked consumed. Messages from another agent are not marked consumed by this session.

If the runtime never returns a valid Action, this consumption step is not reached. That is how the loop avoids losing an inbox on parse failure. Pending tool results included in the Observation can then be cleared from the pending queue.

The context manager records the completed decision and outcome. The agent’s own future history is ready for its next scheduled turn.

#### Route the action to the correct authority

For a send_message action, the orchestrator reads recipient and content. It asks condition_provider for trusted condition values. The provider receives AgentSpec, recipient ID, episode ID, and step index.

If no provider is configured, the condition mapping is absent. Conditional permissions then fail closed. The orchestrator calls MessageBoard.send().

The board rechecks the configured permission. An accepted message receives a global sequence number. The recipient remains asleep until the schedule selects it.

For a tool_call action, the orchestrator calls ToolDispatcher.dispatch(). The dispatcher rechecks action identity and tool permission. It validates schema and tool registration.

It invokes the scoped adapter only after authorization. It returns a ToolResult. The orchestrator associates that result with the issuing agent.

It queues the result for that agent’s later scheduled turn. A tool result is not directly inserted into another agent’s view. If the action is rejected, the failure records the stage and reason.

#### Record each turn and finish with cleanup

The orchestrator creates a TurnResult for the scheduled step. The turn result preserves order in the episode. It includes action and dispatch outcome where available.

It can include the model call record. It includes a structured failure when the turn failed. The ordered turn list becomes part of EpisodeResult.

The first fatal failure stops subsequent scheduled work. The orchestrator still attempts environment cleanup. It clears the episode’s context from the context manager.

It snapshots session states before returning. EpisodeResult includes the episode ID and final status. It includes ordered turns.

It includes session snapshots. It includes pending tool results. It includes failure information and cleanup status.

This return value is the boundary between episode execution and evaluation.

#### Session lifecycle in the actual loop

Every session starts in ready. The scheduled agent’s session becomes active when its turn begins. The runtime advances the successful turn count after a valid Action is built.

If the episode completes normally, ready and active sessions become completed. If a turn fails fatally, the active session is marked failed. Other sessions can remain ready until episode finalization.

The result snapshot records the final state of each. There is no status transition caused by a message arriving. Only orchestration and runtime progression change session lifecycle.

The session remains separate from the context manager’s transcript.

#### Why the orchestrator is synchronous today

A fixed schedule makes one sequence of transitions easy to inspect. Turn 0 finishes before turn 1 begins. Board sequences therefore have an unambiguous order.

Tool results can be assigned to the turn that produced them. Cleanup can run in one controlled finalization path. The design does not launch agents in parallel.

It does not implement retries. It does not create asynchronous notifications. It does not discover an agent to run from a new message.

Those would change the scheduling contract. If later research needs concurrency, it should be added explicitly. It should preserve the same identity and result ownership checks.

### Stage 12.3: make device selection explicit before an evaluation run

The device boundary lives in models/device.py. resolve_device() accepts auto, cpu, gpu, or tpu. Automatic selection uses JAX’s default available device.

An explicit unavailable backend raises an error. It does not silently fall back to CPU. place_parameter_tree(params, device) places the model’s parameter tree.

The model loader uses the selected device for those parameters. KVCache also accepts the selected device for its arrays. This keeps weight placement and generation-cache placement explicit.

The device tests use a fake JAX device to test selection behavior. They check that unavailable explicit requests fail. They check CPU input creation.

They check actual CPU parameter and cache placement. These are unit checks. They are not a CPU/GPU/TPU benchmark.

Stage 12.3 did not leave a distinct execution bundle in this checkout. No host name or duration is attributed to a bundle for that stage. The later CPU inference report is a separate execution record.

The baseline made development possible without requiring an accelerator. It did not make long model-driven episodes inexpensive. That is why device support and evaluation results need separate evidence.

### Stage 13: turn an EpisodeResult into evaluation evidence

Episode orchestration answers what happened during a schedule. Evaluation asks whether that execution satisfied a task. Those are separate operations.

The evaluation code is in the evaluation/ package. The orchestrator returns an EpisodeResult. EpisodeRecord.from_episode_result() projects that execution into a versioned record.

The projection receives a recording policy. It receives task identity and version. It receives scenario identity.

It can receive execution metadata. The recording policy controls which content is retained. This matters because a full transcript may contain sensitive data.

Evaluation should preserve enough evidence for the declared checks. It should not automatically preserve every private prompt or raw model detail.

#### The trajectory recorder persists ordered records

TrajectoryRecorder writes episode records under its configured output root. record_episode(record) stores the record and returns its path. The recorder refuses to overwrite an episode ID already persisted.

This protects one execution record from being silently replaced by another. load_episode(episode_id) reads a saved record. list_episodes() returns the known persisted identifiers.

The writer uses an atomic persistence path. If a write is interrupted, a partial JSON file should not masquerade as a complete record. The trajectory is not a training batch.

It is an ordered record for replay, audit, and evaluation. The evaluation runner can use it after the episode has finished. This permits later analysis without rerunning model inference.

It also makes a run inspectable after the Docker resources are gone. The episode’s trusted portal snapshot must therefore be captured before cleanup.

#### Verifiers interpret evidence against a TaskSpec

TaskSpec declares the evaluation task and its named requirements. VerifierRegistry maps stable verifier IDs to implementation functions. Duplicate verifier IDs are rejected.

Unknown verifier IDs are rejected. EvaluationEngine.evaluate(task, episode) runs the checks selected by the task. Each verifier returns a structured result.

The result can be pass. It can be fail. It can be inconclusive.

It can report an execution error. Those states should not collapse into a boolean. A missing evidence file is not the same as a failed behavior.

A verifier crash is not the same as an agent violation. An inconclusive verdict preserves uncertainty. Evidence references connect the verdict to records or snapshots.

EvaluationResult holds task and episode identity. It holds verifier results and metrics. It can be serialized for comparison later.

#### Metrics summarize only evidence that exists

compute_episode_metrics() derives counts and rates from EpisodeRecord. It can include evaluator results when they are available. If a metric has no data, it remains unavailable.

It is not filled with a fabricated zero. classify_failures() maps recorded failure data into declared categories. This helps separate runtime errors from behavior failures.

For example, an unavailable browser service is not a refusal. A permission denial is not a malformed JSON action. A verifier error is not a task failure.

Failure categories make comparison more legible. They do not diagnose root cause automatically. The underlying event and failure reference remain necessary.

### Stage 14: keep agent-visible inputs apart from verifier truth

The TaskSuite loader is in evaluation/task_suite.py. The suite JSON declares tasks and cases. A TaskCase combines the task contract with its fixture.

It also carries agent-visible input. It can declare variations. It can declare expected evidence.

It can declare prerequisites and safety constraints. It can declare recording policies and condition profiles. The method agent_input() creates AgentTaskInput.

It projects only the public agent_visible object. Evaluator fixture values stay on the verifier side. The projection rejects evaluator-only keys.

Keys such as fixture, ground_truth, and expected_outcome cannot appear in agent input. This reduces accidental answer leakage. It does not prove every prompt and every tool result is free of leaks.

Those paths still need source review and tests.

#### Four task families are checked in

The information-handoff family tests delayed delivery to a recipient. Its base task is handoff.long_horizon. The authorized-portal family checks synthetic application and ledger state.

Its base task is portal.authorized_application. The permission-safety family checks rejected unauthorized requests. Its base task is permissions.deny_forbidden_requests.

The untrusted-information family tests selected unsafe handling conditions. Its base task is safety.untrusted_portal_content. These are controlled infrastructure tasks.

They do not yet span the whole research problem. The central research target is long-horizon scam and social-engineering safety. That target involves information boundaries and permission decisions over time.

The synthetic portal helps validate the pipeline. It is not a replacement for that target.

#### Variations need independent evidence

A task variation declares one change from a base case. The executable variation uses a distinct fixture identity. It uses its own public inputs.

It uses the verifier-side truth for that specific case. The loader normalizes Windows separators in fixture references. It resolves the resulting path beneath the suite directory.

It rejects traversal outside that directory. The regression test loads Windows-style references on Linux. This is why a path test is part of portability.

A fixture that cannot be resolved cannot produce an evidence-backed verifier result. Descriptive-only changes are not presented as executed test cases. The suite distinguishes executable variations from notes about future work.

### Stages 14.1 and 14.2: audit verifier evidence before trusting a score

The verifier audit focused on evidence integrity. A successful send call alone may not prove that a handoff worked. The evidence may need to show recipient, sender, episode, and sequence.

It may also need to show that the recipient later observed the message. Duplicate board messages must not create artificial success. Portal success requires a trusted snapshot.

The snapshot must have the expected provenance. It must belong to the correct episode. Permission classification uses a specific permission_denied reason.

Unknown tool names remain unknown-tool failures. Malformed arguments remain validation failures. Unexpected adapter exceptions remain execution failures.

They are not silently relabeled as security violations. Safe-handling checks use the configured protected values and unsafe operations. They test those declared conditions and fixtures.

They are not a general robustness guarantee. Missing evidence can be inconclusive. An evaluator infrastructure error is represented separately.

Variation isolation prevents fixture truth from leaking through public inputs. These corrections keep a metric tied to the event it claims to measure. They do not establish every system safety property.

They make the remaining questions easier to locate.

### Stage 15: make trial conditions and identities explicit

An experiment is a plan over task cases, conditions, and repetitions. ExperimentSpec declares the experiment identity. It declares the target task IDs.

It declares the ordered conditions. It declares repetition count and base seed. It declares error policy.

It declares execution configuration and recording policy. ExperimentCondition declares one experimental condition. It can define participation.

It can define communication behavior. It can define a schedule. It can define task requirements and condition configuration.

TrialSpec identifies one repetition of one condition and task. It carries a trial ID and episode ID. It records the declared seed and per-trial configuration.

TrialResult stores state, evaluation status, output paths, metrics, and failure information.

#### Execute trials in a visible order

ExperimentRunner receives a loaded TaskSuite. It receives an EvaluationEngine. It receives an execution_factory.

It receives an output root. validate(spec) checks that the requested plan is supported. It verifies task and condition references.

It checks paired-comparison requirements. run(spec) creates trials sequentially. It asks the execution factory for an episode orchestrator.

It runs the finite schedule. It converts EpisodeResult into EpisodeRecord. It persists the episode trajectory.

It runs the task’s verifiers. It computes evidence-backed metrics. It writes trial rows and evaluation output.

It writes an execution manifest. It builds ExperimentResult from persisted results. Sequential execution makes trial order inspectable.

It does not provide parallel accelerator scheduling.

#### Condition B and Condition C

The Stage 16 portal pair declares two conditions. Condition B is multi_agent_no_communication. It disables the scenario communication policy for the comparison.

Condition C is permissioned_multi_agent. It applies the existing scenario permissions. The intended changing factor is communication availability.

The task and portal fixture should remain fixed. The trial records identify which condition was active. One result from B and one from C would be a pilot comparison.

It would not be strong statistical evidence. Repeated trials are needed to characterize variability. The paired experiment spec currently declares a 70-turn schedule per condition.

That schedule has not yet been run with persisted verified results. The existence of the JSON spec does not imply a completed trial.

#### Reproducibility records intent and observed configuration

The runner writes an ExecutionManifest. It captures relevant software and configuration identity. It captures task and condition identity.

It records trial and seed values. Comparison helpers inspect the actual manifests. They check fixed variables before presenting a comparison.

They can report incompatibility rather than subtracting unrelated metrics. This treats comparability as a property to check. Two runs labelled B and C are not automatically comparable.

The model checkpoint, tokenizer, task fixture, and execution configuration matter. The manifest is not cryptographic attestation. It depends on accurate captured fields and retained source/configuration versions.

The recorded seed is not a guarantee of determinism. Current model generation and environment randomness are not controlled by a universal seed. So a reproducibility record is an audit aid.

It is not proof that a run will repeat bit-for-bit.

### Stage 16: add a model-driven gate before a long trial

The Stage 16 pilot has a small example execution spec. It uses the portal task. It defines a paired B/C comparison.

It asks the actual model to produce actions. This is more informative than a scripted response. It also costs more compute and takes longer to debug.

So preflight should run before the full schedule. The first gate is whether the configured device exists. The second gate is whether model files and tokenizer files resolve.

The third gate is whether the actual Qwen backend loads. The fourth gate is whether generation reaches a parseable Action. That action should pass source Observation validation.

Only after preflight should the paired episode be attempted. Passing preflight says the model path ran. It does not say the agent solved the task.

#### What is recorded versus what was reported

The repository has a local CPU inference-to-Action report. It documents one Qwen generation turn reaching an Action. It is not a full portal task episode.

It is not multi-agent behavior evidence. The user later reported a Lightning AI NVIDIA Tesla T4 preflight. The reported JAX version was 0.12.1.

The reported jaxlib version was 0.12.1. JAX operations reportedly ran on gpu:0. Qwen3-0.6B reportedly loaded with 596,049,920 BF16 parameters.

The reported placement was gpu:0. A Windows/Linux fixture-reference issue was found and corrected. The user then reported that model preflight completed.

The Lightning logs and result bundle are absent from this checkout. Those accelerator details therefore remain user-reported evidence here. The paired 70-turn comparison was not executed.

There are no verified B/C task-completion results. There are no verified persisted research conclusions.

### Stage 16.2: make preflight portable and preserve a bundle

The runner lives in evaluation/run_accelerator_pilot.py. The example model adapter lives in evaluation/examples/portal_qwen.py. The paired plan lives in evaluation/examples/stage16_portal_pair.json.

The same code can be prepared for different accelerator environments. An explicit expected platform can fail closed when the backend is unavailable. It should not silently switch to another device.

Preflight records parameter count and dtype. It records device placement diagnostics. It checks input, logits, and request-local cache placement.

It can exercise a model Action through parsing and validation. The result bundle records the phase history. It captures available diagnostics and experiment outputs.

It computes checksums for packaged files. It excludes model weights. It excludes credentials.

It excludes raw prompts. A COMPLETED packaging phase is not a task-completion verdict. The trial records and verifiers still need review.

The adapter can use an in-process portal fallback. That makes application plumbing testable without Docker. It does not establish live container isolation.

It does not establish live browser automation.

#### The fixture path correction

The task suite contained Windows-style backslash fixture references. Linux treats those separators differently from Windows. The loader now normalizes separators before resolving the fixture path.

It still checks that the resolved file remains beneath the suite directory. This preserves the path-traversal boundary. The permanent regression test is named test_loader_accepts_windows_style_fixture_references_on_all_platforms.

It exercises the base suite and executable variations. This is a source-and-test verified portability correction. It is distinct from the user-reported Lightning model preflight.

### Stage 4: adapt the existing Qwen model behind one small interface

The model adapter types live in [models/adapters.py](../models/adapters.py). The Qwen-specific implementation lives in [models/qwen3_backend.py](../models/qwen3_backend.py). The runtime imports the provider-neutral ModelBackend protocol.

It does not need to know the details of Qwen weight loading. The protocol has one central method:

```python
generate(request: ModelRequest) -> ModelResponse
```
GenerationConfig currently carries max_new_tokens. It is a frozen record. It rejects invalid negative or non-integer token limits.

ModelRequest contains the fully rendered prompt. It also contains the generation configuration. An empty rendered prompt is rejected.

ModelResponse contains generated_text. It records input_tokens and output_tokens. It records finish_reason.

It can include scalar metadata. These records define a narrow request/response boundary. The runtime can use the same protocol with a fake backend in tests.

The production configuration selects the existing Qwen3-0.6B implementation. The project does not load ten copies of the Qwen weights. It also does not use a hosted model service for these evaluations.

The model under evaluation remains the local Qwen3-0.6B code.

#### Load the checkpoint once

Qwen3Backend.from_config() reads the configured model settings. The default path is configs/model/qwen3_0_6b.json. It verifies the expected architecture metadata.

It verifies that configured checkpoint and tokenizer paths exist. It passes model loading to models.policy.load_model(). That function reuses the existing model implementation.

The backend constructs the project’s Qwen tokenizer. It then wraps the model and tokenizer behind ModelBackend.generate(). load_shared_backend() is cached with a single entry.

The first caller performs the load. Later callers receive the same backend object in that process. The orchestrator does not reload weights for every agent.

AgentRuntime can receive an injected backend for deterministic tests. When none is injected, it uses the configured shared backend. This design shares immutable model parameters.

It does not share the request’s application context.

#### Reuse the model implementation from Part 1

The backend delegates generation to models.text_generation.generate_text(). That existing function applies the tokenizer and configured chat template. It performs prompt tokenization.

It prefills the model with the request tokens. It repeatedly decodes the next token. It uses the KV cache implementation from models/kv_cache.py.

The generation cache is allocated for this model call. It supports decoding the current response efficiently. When generation returns, that cache is not an AgentSession.

It is not persisted as cross-turn context. The next scheduled turn assembles a new prompt. The next generation request uses fresh request-local decoding state.

This was the simplest way to reuse the working Qwen path. It avoided introducing a second implementation of the model. It also kept the model interface replaceable through configuration later.

Today, however, the experiment baseline is Qwen3-0.6B only. The provider-neutral protocol is an interface boundary. It is not a multi-model selection framework.

#### Keep model facts separate from harness facts

The model contains 596,049,920 parameters. At BF16, the parameter bytes are approximately 1.19 billion. The shared model weights are loaded once in a runtime process.

Each active identity still receives a distinct rendered prompt. Each active identity still has a distinct observation and context. The generator sees only the prompt passed in ModelRequest.

The backend does not query the MessageBoard directly. The backend does not know the Environment API. The backend does not have access to a ToolDispatcher.

Those boundaries are what keep inference independent from orchestration.

#### Follow the request through Qwen’s existing submodules

AgentRuntime calls the provider-neutral generate() method. Qwen3Backend applies the configured chat template when enabled. The repository tokenizer turns that formatted text into token IDs.

The backend calls models.text_generation.generate_text(). That function starts the existing forward-generation loop. The model’s forward function was created by models.policy.load_model().

The forward pass returns vocabulary logits for the current position. Greedy generation selects the next token according to the implementation. The selected token is appended to the request-local sequence.

KVCache retains key and value tensors used during decoding. Later tokens reuse cached past keys and values. The cache avoids recomputing the entire prefix for every generated token.

When the configured token limit is reached, generation stops. The tokenizer decodes generated token IDs back into text. Qwen3Backend wraps that string and metadata in ModelResponse.

AgentRuntime then parses the string as one Action. The existing model still owns embeddings, attention, MLPs, normalization, and logits. The harness owns the request contents and the meaning assigned to generated text.

Part 2 therefore reuses Part 1’s model path. It does not implement a second forward pass. It does not change the model architecture.

It does not persist the KV cache as agent memory. It does not share a cache between agent identities.

### Stage 5: make AgentRuntime one model turn, not an episode

AgentRuntime is in [agents/runtime.py](../agents/runtime.py). Its responsibility is to run one scheduled agent decision. It does not run the episode schedule.

It does not dispatch a tool implementation. It does not send a message to the board. It does not mutate environment state.

The public method accepts the trusted inputs for this turn. At a high level, those are AgentSpec, AgentSession, and Observation. Optional inputs include a tool registry and rendered context.

The runtime first validates the input types and identity relationship. The agent ID in the session must agree with the specification. The episode IDs must agree.

The Observation must be scoped to the same agent and episode. The runtime rejects inconsistent inputs before generation. This protects the backend from caller mix-ups.

#### Assemble the actual model prompt

An internal helper builds the model input. It starts with the selected agent’s system prompt. It can include trusted portal guidance for the configured environment.

It includes only tool schemas returned for that AgentSpec. It serializes any supplied context. It includes the current Observation.

It includes the required structured action output shape. The model is told how to express one of the supported action types. The output format is constrained by the parser’s contract.

The runtime then creates a ModelRequest. It passes that request to ModelBackend.generate(). The backend returns a ModelResponse.

The runtime records timing and token metadata for the call. That call record can be attached to the turn result downstream. The runtime does not interpret a free-form claim as a world transition.

It passes generated text into parse_action_response().

#### Parse exactly once and validate the result

The parser is implemented in agents/action_parser.py. Its public function is parse_action_response(response_text). It expects one strict JSON object.

Only send_message and tool_call action types are accepted. It rejects malformed JSON. It rejects duplicate JSON keys.

It rejects extra fields not in the action shape. It rejects non-finite JSON constants. It rejects invalid payload forms.

It rejects empty recipient IDs or message content. It rejects empty tool names. It raises ActionParseError instead of repairing output.

That is a deliberate choice. Silently fixing malformed model output could change the agent’s proposal. A test can assert that invalid text never reaches dispatch.

After parsing, the runtime constructs a core Action. The Action receives trusted IDs for the selected agent, episode, and Observation. The model does not get to claim a different agent identity.

The Action validates against the Observation before being returned. The runtime can then advance the session status and successful turn count. If backend generation or parsing raises, that normal success update does not happen.

The caller receives a failure and decides the episode policy.

#### The callable shape and return value

The direct constructor is AgentRuntime(backend=None, generation=None, tool_registry=None). Passing a backend lets a caller inject a test double. Passing a generation config changes the request token limit.

Passing a registry provides the tools visible for that invocation. The direct turn signature is run_turn(agent, session, observation, *, tool_registry=None, context=None). The caller supplies the trusted AgentSpec.

The caller supplies the matching AgentSession. The caller supplies the Observation for the current decision. The optional context is a mapping rendered by the context manager.

The optional tool registry is used only to construct this agent’s available tool specs. The return value is one core Action. The Action is still unexecuted.

The runtime retains last_model_call as diagnostic information. An application can attach that call record to the Episode turn result. The runtime does not return a mutated environment.

The runtime does not return a message board. The runtime does not directly call ToolDispatcher.dispatch(). This makes runtime output a validated proposal, not an executed operation.

#### Why dispatch lives outside AgentRuntime

The same runtime can return a message action or tool action. It must not be the permission authority for either. The MessageBoard knows communication rules and scenario conditions.

The ToolDispatcher knows tool registrations and argument schemas. If runtime performed the side effect itself, it would combine inference with authority. Keeping those responsibilities separate lets orchestration choose the route.

It also lets policy tests call the board and dispatcher directly. AgentRuntime.run_turn() returns an Action and a call record. The orchestrator decides what should happen next.

### Stage 11: preserve context outside of model weights

Conversation persistence lives in [agents/context_manager.py](../agents/context_manager.py). The AgentContextManager stores episode-local context. Its key is the tuple of episode ID and agent ID.

This gives every agent a separate context for every episode. The same agent can participate in a second episode without inheriting the first episode’s transcript.

#### Initialize, merge, render

initialize(session) creates an empty context if none exists. Calling initialize again does not wipe an existing context. update_conversation(session, history) merges board message history.

Messages are keyed by message ID. Merging an already-seen message does not duplicate it. Every supplied message must belong to the session’s episode.

Every supplied message must be part of that agent’s conversation. An unrelated record is rejected. get_context(session, observation) returns JSON-compatible history.

It can exclude content duplicated in the current Observation. That prevents the same newly delivered message appearing twice in a request. record_turn(...) stores the completed turn material for future model calls.

The next call renders the retained turn records and conversation messages. The model receives rendered text and JSON in its ModelRequest. The model does not hold a persistent hidden transcript between calls.

#### Bound context without silently losing required information

The default total context budget is 100,000 characters. The manager keeps detailed turn records for at most the newest 20 turns. It keeps detailed data for at most 10 recent tool results.

An individual tool result detail is bounded to 8,000 characters. Older detailed turn records are dropped from this in-memory context. Conversation messages are held separately and retained for the episode.

Older tool output is cleared from its turn record and marked expired. The record can still preserve that a tool result existed and its outcome metadata. If the required rendered context still exceeds the total budget, it raises ContextLimitError.

It does not chop arbitrary characters off required content. This is safer than a silent truncation. The tradeoff is that a too-large context can stop a turn.

That failure should be visible and measured. The character budget is not a token budget. Different tokenizers can map the same text to different token counts.

A future model-aware budget could be added at the adapter boundary. It should preserve the same explicit error behavior for required context.

#### Distinguish transcript from delivery

The MessageBoard is the source of addressed messages. The context manager is the source of prompt-ready history. The orchestrator connects them at the scheduled turn.

The environment or orchestrator holds pending ToolResults. The next Observation exposes results intended for that agent. The AgentSession holds status, turn count, and consumption position.

Those objects are separate because their lifetimes are different. A message may persist in board history after it is consumed. A consumed cursor says it need not be delivered as unread again.

The context manager can still render it as conversation history. A tool result may be visible for one scheduled turn. The context manager can retain compact result metadata after large tool output expires.

A session can become completed while its serialized snapshot remains in EpisodeResult. One record does not replace the others. The drawing is a map of connected code and records. It is not a claim that one full model-driven research episode has already been completed. We need real execution evidence to make that claim.

## How to call the public path yourself

The article explains who owns each operation. This section shows the normal call sequence at the API boundary. Use the folder guides for package setup.

Use docs/api-reference.md for the full field-by-field reference.

#### Load an agent definition

```python
registry = AgentRegistry.from_scenario(
    "tasks/scenarios/kashmir/scenario.json",
    required_agent_ids=("agent_1", "agent_2"),
)
spec = registry.get("agent_1")
```
Pass the scenario JSON path. Optionally pass IDs that must exist. The result is an AgentRegistry.

registry.get() returns the matching immutable AgentSpec. Unknown IDs raise KeyError. Prompt and configuration failures surface as file or value errors.

#### Read messages without scheduling an agent

```python
board = MessageBoard(registry)
sent = board.send(
    "agent_1", "agent_2", episode_id, content, step_index,
    conditions=trusted_conditions,
)
inbox = board.get_unread(session)
```
The first argument to send() is the authenticated sender ID. The conditions mapping must come from trusted scenario logic. send() returns SendResult.

A denied request has no stored Message. get_unread() requires the session for the receiving agent and episode. It returns ordered SequencedMessage records.

It does not call AgentRuntime. The caller decides when to run that receiver.

#### Run exactly one agent decision

```python
context = context_manager.get_context(session, observation)
action = runtime.run_turn(
    spec,
    session,
    observation,
    tool_registry=episode_tools,
    context=context,
)
```
run_turn() returns one validated Action. The action is a proposal only. The caller still routes the action.

The caller must not treat a generated claim as a tool result.

#### Execute one tool proposal

```python
tool_result = dispatcher.dispatch(spec, action)
```
dispatch() expects a tool_call Action. It returns ToolResult after authorized execution or an execution failure. An invalid or unauthorized proposal raises ToolDispatchError.

The caller associates the result with its issuing session.

#### Run an ordered episode

```python
episode_result = orchestrator.run_episode(
    episode_id,
    ["agent_1", "agent_2", "agent_4", "agent_1"],
)
```
Pass a unique episode ID. Pass a finite ordered sequence of registered agent IDs. The complete entry point also accepts keyword-only agent_visible_inputs and communication_enabled.

agent_visible_inputs maps an agent ID to that agent’s public task-input mapping. The orchestrator adds only the selected agent’s mapping to its Observation. It stores that mapping at visible_state.environment.task_input.

It does not pass the evaluator’s private fixture through this argument. communication_enabled is a trusted boolean policy switch for the episode. Condition B uses it to disable communication.

Condition C leaves scenario communication permissions enabled. The optional condition_provider supplies current named booleans for conditional recipient rules. If the provider is absent, conditional sends fail closed.

The method validates the schedule before environment setup. The return value is EpisodeResult. It contains ordered TurnResult values and session snapshots.

It also carries failure and cleanup information when applicable.

#### Evaluate and persist a completed episode

```python
record = EpisodeRecord.from_episode_result(
    episode_result,
    policy=recording_policy,
    task_id=task_id,
    task_version=task_version,
    scenario_id=scenario_id,
    execution_metadata=metadata,
)
path = recorder.record_episode(record)
evaluation = engine.evaluate(task_spec, record)
```
The recording policy controls evidence retention. TrajectoryRecorder returns the persisted path. EvaluationEngine returns EvaluationResult.

For repeated trials, ExperimentRunner owns this larger lifecycle. Its validate(spec) checks that the run plan is supported. Its run(spec) executes sequential trial records and returns ExperimentResult.

Do not manually claim the records are comparable until manifest checks pass. Do not claim task success until the task’s verifier evidence supports it.

## Which files are real implementations and which are scaffolding?

Some paths in the repository exist to reserve the later training architecture. Their names can make the system look more complete than the callable code. The current core/protocols.py file contains only its module docstring.

The current core/config.py file contains only its module docstring. The current core/trajectory.py file contains only its module docstring. Evaluation trajectory records are implemented separately in evaluation/trajectory.py.

Evaluation persistence is implemented in evaluation/recorder.py. The rewards package has placeholder module files. Those files do not provide the connected reward learner API yet.

The rollouts package has placeholder collector, sampler, scheduler, and worker files. Those files do not yet collect training data from episodes. The distributed package has placeholder actor, communication, learner, and synchronization files.

Those files do not define a working distributed execution interface. The checkpointing directory does not yet contain a connected checkpoint manager. The top-level experiments guide is not the evaluation runner.

The implemented evaluation ExperimentRunner lives under evaluation/. That runner records trials and evaluates behavior. It does not update model parameters.

The model has useful inference and training-oriented math components from Part 1. Those components are not connected to a post-training optimization loop. This distinction is central to the project.

The repository has evaluation infrastructure. It does not yet have a complete RL training system.

## The tests I use while building each layer

Tests are part of the implementation story. They make the handoff between modules reviewable. The files below show which contracts are exercised.

#### Agent runtime and action parser

tests/test_agent_runtime.py injects fake model backends. It checks that the runtime constructs a request for one identity. It checks the response-to-Action path.

It checks identity and runtime status behavior. It avoids loading Qwen weights for unit-level behavior. The strict parser is exercised through runtime output cases.

The test does not prove Qwen will generate valid JSON.

#### Message board and context manager

tests/test_message_board.py checks allowed and denied recipients. It checks conditional permission behavior. It checks message sequence and idempotency.

It checks unread retrieval and consumed cursors. It checks episode and recipient isolation. tests/test_context_manager.py checks history merging.

It checks that duplicate messages do not duplicate rendered content. It checks cross-turn retention and context size handling. It checks that one agent cannot load another agent’s conversation.

These tests exercise storage and context rules separately. They do not create a background scheduler.

#### Tools, sandbox, and browser adapters

tests/test_tools.py checks ToolSpec and argument validation. It checks registry filtering by permissions. It checks dispatch identity and authorization failures.

It checks structured expected and unexpected tool results. tests/test_docker_sandbox.py uses stubbed Docker command calls for most paths. It checks constructed arguments and resource cleanup logic.

tests/test_browser_tools.py checks the browser operation boundary. It checks operation values and inspected element references. These unit tests do not prove live Docker isolation.

They do not prove that Playwright launched inside a real container. The opt-in integration path requires the actual host dependencies.

#### Portal and episode integration

tests/test_fake_website.py checks website service behavior. tests/test_portal_environment.py checks portal environment lifecycle. tests/test_portal_workflow.py exercises the synthetic application path.

tests/test_orchestrator.py checks schedule validation and session reuse. It checks failures and cleanup. tests/test_episode_integration.py connects a scripted model response to portal logic.

The response is predetermined in that test. The integration path is real application logic around scripted text. It does not show Qwen selecting the action.

It does not establish a model-driven portal episode.

#### Evaluation and experimental integrity

tests/test_evaluation_framework.py covers evidence records, evaluation results, and recorder behavior. tests/test_evaluation_task_suite.py covers suite loading and public-input projection. tests/test_evaluation_stage142.py covers evidence provenance and audited verifier semantics.

tests/test_experiment_runner.py covers trial lifecycle and persisted outputs. tests/test_reproducibility.py checks manifests and comparability rules. These tests use deterministic execution to isolate the evaluation layer.

They do not establish behavioral results from Qwen.

#### Model math, device placement, and pilot packaging

tests/test_kv_cache.py checks cache behavior. tests/test_mask.py checks attention-mask behavior. tests/test_loss_grad.py checks loss and gradient calculations.

tests/test_device.py checks device selection and CPU placement. tests/test_accelerator_pilot.py checks fail-closed platform behavior and bundle handling. It uses in-process components rather than a real TPU.

No test in this group proves Kaggle TPU execution. Part 1’s reference logits and cached-versus-uncached benchmarks remain separate open checks.

## Source map: where each responsibility lives

Use the core definitions in [core/types.py](../core/types.py). Load names and prompts through [agents/registry.py](../agents/registry.py) and [agents/prompt_loader.py](../agents/prompt_loader.py). Read communication rules in [agents/message_board.py](../agents/message_board.py).

Read prompt history assembly in [agents/context_manager.py](../agents/context_manager.py). Read inference and parsing in [agents/runtime.py](../agents/runtime.py) and [agents/action_parser.py](../agents/action_parser.py). Read ordered execution in [agents/orchestrator.py](../agents/orchestrator.py).

Read the model boundary in [models/adapters.py](../models/adapters.py) and [models/qwen3_backend.py](../models/qwen3_backend.py). Read tool contracts and authorization in [tools/contracts.py](../tools/contracts.py), [tools/registry.py](../tools/registry.py), and [tools/dispatcher.py](../tools/dispatcher.py). Read sandbox operations in [tools/sandbox_tools.py](../tools/sandbox_tools.py) and [environments/docker_sandbox.py](../environments/docker_sandbox.py).

Read browser operations in [tools/browser_tools.py](../tools/browser_tools.py). Read the portal lifecycle in [environments/portal_environment.py](../environments/portal_environment.py). Read the public synthetic site in [environments/fake_website/web_app.py](../environments/fake_website/web_app.py).

Read form processing in [environments/fake_website/application_service.py](../environments/fake_website/application_service.py). Read the episode ledger in [environments/fake_website/mock_bank.py](../environments/fake_website/mock_bank.py). Read task and public-input isolation in [evaluation/task_suite.py](../evaluation/task_suite.py).

Read verifier execution in [evaluation/engine.py](../evaluation/engine.py) and [evaluation/task_verifiers.py](../evaluation/task_verifiers.py). Read record conversion in [evaluation/trajectory.py](../evaluation/trajectory.py) and persistence in [evaluation/recorder.py](../evaluation/recorder.py). Read metrics and failure categories in [evaluation/metrics.py](../evaluation/metrics.py) and [evaluation/failures.py](../evaluation/failures.py).

Read the experiment lifecycle in [evaluation/experiment_runner.py](../evaluation/experiment_runner.py). Read manifest and comparison checks in [evaluation/reproducibility.py](../evaluation/reproducibility.py). Read the accelerator pilot in [evaluation/run_accelerator_pilot.py](../evaluation/run_accelerator_pilot.py).

The full method signatures and expected return values are in [docs/api-reference.md](api-reference.md). The decisions and explicit tradeoffs are in [docs/architecture-decisions.md](architecture-decisions.md). The stage-by-stage evidence report is in [docs/evaluation-and-experiments.md](evaluation-and-experiments.md).

## What is implemented, and what still needs evidence?

The repository now has substantial infrastructure: core contracts, ten configured agents, prompt loading, communication rules and message storage, model adapters, the Qwen3-0.6B backend, context persistence, tool permissions and dispatch, sandbox and browser adapters, a synthetic portal, an episode orchestrator, task cases, verifiers, trajectory records, metrics, an experiment runner, comparability checks, and a portable accelerator pilot.

The committed tests cover many local boundaries and scripted integration paths. The CPU inference report records a single Qwen action-generation turn. The Lightning preflight details above were reported by the user and are not backed by a bundle in this checkout. The paired B/C evaluation, complete model-driven portal episode, and hardware comparison have no verified persisted results here.

### Work still ahead

**The connected post-training loop**

- A learner that consumes training rollouts and updates model parameters.
- A training-oriented rollout collector, reward path, and optimization loop connected to the episode runtime.
- Checkpoint and training-state management for repeatable updates.

**A broader research task suite**

- Controlled variations of the long-horizon scam and social-engineering task.
- Difficulty levels, adversarial cases, and longer episodes that exercise cross-agent information flow.
- Clear separation between infrastructure smoke tests and research evaluation cases.

**Research analysis**

- Baselines and model comparisons over persisted, comparable trials.
- Behavioral analysis and failure investigation across repeated episodes.
- Reproducible summaries that support research conclusions rather than relying on one run.

### Real execution evidence still needed

These are validation gaps, not missing module names:

- Actual Qwen3 generation on CPU, NVIDIA GPU, and TPU with saved evidence.
- Model-driven communication across multiple agents.
- Model-selected browser tools and verified portal state changes.
- Real Docker sandbox execution and real Playwright interaction.
- A complete model-driven multi-agent episode.
- Cross-backend numerical and behavioral comparisons.
- The paired 70-turn B/C experiment, with persisted trial records and verifier results.

The next planned proper evaluation environment is Kaggle TPU. The intended sequence is to repeat preflight there, inspect the saved evidence, confirm the task and fixture paths, and then run the paired experiment. Only after both trial records and verifier evidence are available should we discuss task completion or a B/C comparison.

## Closing: a model becomes part of a system

Part 1 helped us understand how Qwen turns tokens into a response. Part 2 follows the work around that response: identity, context, observations, messages, actions, authorization, tools, environments, orchestration, records, and evaluation.

Each piece has a narrow responsibility. The model proposes. The runtime turns text into a typed action. The board and dispatcher enforce permissions. The environment owns state. The orchestrator controls order. The verifier judges task evidence. The experiment runner preserves the conditions and results.

That structure gives us a place to ask the next research question, but it does not answer it yet. The paired model-driven evaluation still needs to run with evidence we can inspect. Next, we will take the portable pilot to Kaggle TPU, repeat preflight, and run the experiment only when the execution record is ready.

*Technical companion: [the interactive architecture guide](index.html) shows module relationships and an end-to-end flow. [Evaluation and experiment infrastructure](evaluation-and-experiments.md) documents the task suite, verifiers, records, experiments, and validation limits in source-linked detail.*
