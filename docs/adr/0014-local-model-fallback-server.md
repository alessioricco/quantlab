# 0014 A fallback server for the local model

Date: 2026-12-18
Status: accepted (the user asked for it on 2026-12-18)

## Context

turing serves qwen4 in two ways. A dedicated inference server on port 8001 ("basalt", OpenAI-compatible, model id `qwen4`) answers a tool call in about 1.5 s. Ollama on port 11434 serves `qwen4:35b-a3b-q4_K_M` more slowly, and shares its memory with other projects' models. The user wants quantlab to ask the fast server first and to use Ollama when it does not answer.

The router picks the first eligible model for a task and never retries elsewhere: a failed call is an error for the conversation. Listing both models in the routing table would not help, because the router does not fall through on a runtime failure.

A smoke test on 2026-12-18 showed the port-8001 server accepts the request shape quantlab sends: native tool calls, `response_format` with a strict JSON schema, `seed`, `temperature` and `reasoning_effort: low` (it supports `none`, `low`, `high` and `max`, not `medium`).

## Decision

- **`FailoverModel` (`quantlab.llm.failover`)** wraps an ordered list of servers for one model. The router sees one model, under the first server's name, so routing, probes and the eval pin (`QUANTLAB_EVAL_MODEL=qwen4`) are unchanged.
- **When it escalates:** on a connection failure, a timeout or HTTP 5xx or 429. These mean another server could answer the same request. It does not escalate on another 4xx: a request one server refused would be refused again, and the error must reach the caller.
- **It stays on the fallback** for the rest of its life (one chat session or eval scenario), so a conversation does not alternate between two models whose weights may differ.
- **Provenance:** each call in `agent_model_call` records the server's model that answered (`served_by`), not the routed name, so a result can be traced to the weights that produced it.
- **Privacy:** the wrapped model is local only if every server's host is loopback or trusted. A hosted fallback removes it from private mode and adds a note.
- **Configuration:** `QUANTLAB_LOCAL_FALLBACK_MODEL` and `QUANTLAB_LOCAL_FALLBACK_BASE_URL` (default Ollama on localhost). They apply to `QUANTLAB_LOCAL_MODEL` only, not the small model, and share its context window, tool protocol and reasoning effort.

## Consequences

- An eval round or a chat may run on either server. The two qwen4 builds are not known to be identical (the quantisation of the port-8001 build is not stated), so pass rates are attributed per answering model, from the call records.
- A dead first server costs one failed connection per session, then nothing. A first server that hangs costs one request timeout (`QUANTLAB_REQUEST_TIMEOUT_S`, default 600 s) before escalation.
- The desk digest script (`scripts/desk_digest.py`, `DIGEST_MODEL`) is separate and unchanged; it uses no model on turing today.
