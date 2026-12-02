# Distributed: actor and learner scaffolding only

This folder groups future distributed-runtime topics into actors, communication, learner, and synchronization modules. Each current Python file contains only its module docstring; there is no actor class, RPC call, queue, parameter broadcast, or worker lifecycle API.

## Place in a future system

~~~mermaid
flowchart LR
  Actor[episode or generation actors] --> Transport[request and result transport]
  Transport --> Learner[learner consumes prepared batches]
  Learner --> Sync[versioned parameter synchronization]
  Sync --> Actor
~~~

This is an architectural sketch, not an implemented flow. The current AgentRuntime and EpisodeOrchestrator are synchronous and local. Nothing in this folder is imported by that path.

## Manual use

There is no supported import/call or launch command. The module filenames are topic markers:
- actors.py: future worker processes.
- communication.py: future process boundary.
- learner.py: future update process.
- synchronization.py: future coordination of parameters/state.

## Before adding distributed execution

Define serialized request/response records, ownership of an episode and sample, retries and delivery guarantees, shutdown/failure behavior, worker concurrency, and model-version consistency. Start with a fake local transport and deterministic failure tests. Do not add distributed state to AgentSession or use the message board as an inter-process transport without a separate contract.
