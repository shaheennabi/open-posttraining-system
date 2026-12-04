# From a Model to a Multi-Agent System

Part 2 of the Open Post-Training System series

In Part 1, we opened Qwen3-0.6B and followed a sequence of token IDs through its Transformer layers until the model produced the next-token scores. We built that understanding from the checkpoint, the tokenizer, the model code, and the generation loop.

At the end, we reached an important boundary: **a model that can generate text is only one half of an RL system.**

That sentence leads to a new question. What has to happen around a model so that its output becomes a useful, controlled action in a task?

In this part, I will answer that question by following one decision. A task gives an agent a view of the world. The agent sends that view through its own prompt and history to the shared Qwen model. The model proposes an action. Trusted application code checks the proposal, carries it out if permitted, and asks the world what changed. The result becomes part of a later observation.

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

An **Observation** is the environment’s agent-scoped view for one decision. It carries the episode, step, recipient identity, visible state, and any messages or pending results that are meant for this agent. An **Action** is the structured proposal returned for that decision. It identifies the agent and episode and names the action type and payload.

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

Third is the **current Observation**. It is the environment’s decision-step snapshot for this agent. It may contain fresh visible state, newly received messages, and pending results.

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

The portal was built to make state transitions inspectable. It has a fake website running at a fixed episode-network origin, synthetic applicant information, an application workflow, and a status/ledger view. A browser agent can inspect the page, receive element references, and perform operations against those current elements. It cannot browse arbitrary public websites through this portal tool path.

Portal data is intentionally synthetic. A test can exercise what happens when an applicant’s declared values are entered and submitted, then inspect what the portal’s own state says. This creates a trustworthy source for a portal verifier without exposing real personal information or treating a model-authored statement as a state update.

The browser and sandbox boundaries are also different from the portal’s business rules. Docker and browser adapters control how requests reach the isolated service. The portal application determines whether the submitted data produces an accepted, pending, or rejected state. The final result can then be inspected by the environment and recorded for evaluation.

This is a design boundary, not proof that every possible deployment is isolated. The repository contains code and tests for the adapters. A claim about live Docker isolation or live Playwright behavior requires evidence from an actual run in that environment.

## Let the orchestrator own the episode

The EpisodeOrchestrator is the component that connects the previous pieces into a finite run. It receives an episode ID and an ordered schedule of agent IDs. It validates the schedule, creates episode-scoped resources and sessions, and then processes the schedule one turn at a time.

For each scheduled entry, the orchestrator looks up the trusted AgentSpec and the existing AgentSession. It asks the environment to build an Observation scoped to that agent, retrieves addressed unread messages, obtains the context for the agent, and calls AgentRuntime.run_turn(). The runtime returns a validated Action proposal. The orchestrator then routes a message action to the MessageBoard or a tool action to the ToolDispatcher. It records the result and prepares the state needed for the next scheduled turn.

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

On the first turn, the orchestrator selects Ubaid’s AgentSpec and session. It builds an Observation from the environment’s agent-scoped state. Ubaid’s context starts with his own system prompt and the current observation; no other agent’s private transcript is present. The shared model generates a response, and the action parser converts a valid message proposal into an Action. The board checks Ubaid’s permission to send to Insha, stores the message, and returns a result. The context manager records the completed turn for Ubaid.

Next, the schedule selects Insha. The orchestrator reuses Insha’s session for this episode and retrieves messages addressed to her. Her Observation includes the message from Ubaid. The runtime assembles Insha’s request from Insha’s system prompt, Insha’s own context, that current Observation, and her authorized tools. The shared backend generates again, but this is a separate request. Insha can answer Ubaid or take another permitted action.

Finally, the schedule selects Ubaid again. His original session and context key are reused. His next request includes his saved conversation history and the current environment view. If another agent sent him a message, the orchestrator retrieves it from the board and places it in his Observation. Insha’s private context is never appended to Ubaid’s request.

This answers the central persistence question: on the second Ubaid turn, the first turn is available through the AgentContextManager’s saved, rendered conversation context. New addressed communication and pending tool results enter through the new Observation. The AgentSession only carries lifecycle and cursor state. The shared model’s KV cache from Ubaid’s earlier generation is not the persistence mechanism.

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

The drawing is a map of connected code and records. It is not a claim that one full model-driven research episode has already been completed. We need real execution evidence to make that claim.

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
