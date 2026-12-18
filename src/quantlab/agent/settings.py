# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Agent settings and model construction.

Model names, prices and endpoints live here as configuration (environment variables
with the ``QUANTLAB_`` prefix or the git-ignored ``.env``), never in code. Keys are read
from the process environment at the moment a model is built and are kept out of the
settings object, so they cannot appear in a repr, a log line or a prompt. A key not in
the environment is read from ``.env`` in the working directory, at the same moment and
under the same rule.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlparse

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from quantlab.llm.anthropic import AnthropicModel
from quantlab.llm.failover import FailoverModel
from quantlab.llm.openai_compat import OpenAICompatModel
from quantlab.llm.port import ChatModel, ModelInfo
from quantlab.llm.routing import Router

ANTHROPIC_KEY_ENV = "ANTHROPIC_API_KEY"
LOCAL_KEY_ENV = "QUANTLAB_LOCAL_API_KEY"
DEFAULT_LOCAL_URL = "http://localhost:11434/v1"  # Ollama's OpenAI-compatible endpoint
LOOPBACK = {"localhost", "127.0.0.1", "::1"}


def _dotenv_value(name: str, path: str = ".env") -> str:
    """A value from the git-ignored ``.env`` file, or "" (the file may be absent)."""
    from dotenv import dotenv_values

    try:
        return str(dotenv_values(path).get(name) or "")
    except OSError:
        return ""


class AgentSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="QUANTLAB_", env_file=".env", extra="ignore")

    # Hosted provider (Anthropic Messages API). No default model: the user chooses.
    anthropic_model: str | None = None
    anthropic_small_model: str | None = None
    anthropic_base_url: str = "https://api.anthropic.com"
    anthropic_version: str = "2026-10-21"
    # Effort for the hosted models (output_config.effort). Claude Opus 5.5 defaults to
    # "medium"; the agent's multi-step tool use is run at "high". None sends nothing.
    anthropic_effort: str | None = "high"
    anthropic_small_effort: str | None = None
    # Automatic prompt caching: the ~25k tokens of tool definitions repeat on every call.
    anthropic_cache: bool = True
    anthropic_context_window: int = Field(default=200_000, gt=0)
    anthropic_small_context_window: int = Field(default=200_000, gt=0)
    # US dollars per million tokens. Required for a hosted model: without a price the
    # spend caps could not be enforced.
    anthropic_input_usd_per_mtok: float | None = Field(default=None, ge=0)
    anthropic_output_usd_per_mtok: float | None = Field(default=None, ge=0)
    anthropic_small_input_usd_per_mtok: float | None = Field(default=None, ge=0)
    anthropic_small_output_usd_per_mtok: float | None = Field(default=None, ge=0)

    # Local runtime (any OpenAI-compatible chat-completions endpoint).
    local_base_url: str | None = None
    local_model: str | None = None
    local_small_model: str | None = None
    local_context_window: int = Field(default=8192, gt=0)
    local_native_tools: bool = True
    local_json_schema: bool = True
    # Hosts that count as local in addition to loopback (for a model server on the LAN).
    local_trusted_hosts: list[str] = Field(default_factory=list)
    # reasoning_effort for local thinking models ("none", "low", "medium", "high"); unset
    # leaves the model's default. Measured on qwen4:35b-a3b via Ollama 0.40 (2026-12-10):
    # "low" took warm agent calls from 11-28 s to 3 s by skipping long thinking.
    local_reasoning_effort: str | None = None
    # A second server for the local model, asked only when the first cannot answer
    # (down, timed out, server error): for example a fast inference server first and
    # Ollama behind it. Same context window and reasoning effort. ADR 0014.
    local_fallback_model: str | None = None
    local_fallback_base_url: str | None = None

    # Loop limits and budgets (docs/06-agent.md "Budgets and limits").
    max_tool_rounds: int = Field(default=20, ge=1)
    conversation_spend_cap_usd: float = Field(default=2.0, ge=0)
    daily_spend_cap_usd: float = Field(default=10.0, ge=0)
    max_output_tokens: int = Field(default=16_000, gt=0)
    review_max_output_tokens: int = Field(default=4_000, gt=0)
    request_timeout_s: float = Field(default=600.0, gt=0)
    job_poll_max_s: float = Field(default=120.0, ge=0)
    store_prompts: bool = True

    # Optional routing override: task type -> ordered model names.
    routing: dict[str, list[str]] = Field(default_factory=dict)


@dataclass
class ModelSetup:
    models: dict[str, ChatModel] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def is_local_url(url: str, trusted: list[str]) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in LOOPBACK or host in {h.lower() for h in trusted}


def build_models(settings: AgentSettings, env: Mapping[str, str] | None = None) -> ModelSetup:
    """Construct the configured models. Never raises for missing configuration: the
    notes say what is missing so the chat can explain it."""
    env = os.environ if env is None else env
    out = ModelSetup()

    key = env.get(ANTHROPIC_KEY_ENV, "") or (
        _dotenv_value(ANTHROPIC_KEY_ENV) if env is os.environ else ""
    )
    hosted = [
        (
            settings.anthropic_model,
            settings.anthropic_context_window,
            settings.anthropic_input_usd_per_mtok,
            settings.anthropic_output_usd_per_mtok,
            "QUANTLAB_ANTHROPIC",
            settings.anthropic_effort,
        ),
        (
            settings.anthropic_small_model,
            settings.anthropic_small_context_window,
            settings.anthropic_small_input_usd_per_mtok,
            settings.anthropic_small_output_usd_per_mtok,
            "QUANTLAB_ANTHROPIC_SMALL",
            settings.anthropic_small_effort,
        ),
    ]
    for name, window, cin, cout, prefix, effort in hosted:
        if not name:
            continue
        if not key:
            out.notes.append(f"{name}: {ANTHROPIC_KEY_ENV} is not set")
            continue
        if cin is None or cout is None:
            out.notes.append(
                f"{name}: set {prefix}_INPUT_USD_PER_MTOK and {prefix}_OUTPUT_USD_PER_MTOK "
                "(needed to enforce the spend caps)"
            )
            continue
        info = ModelInfo(
            name=name,
            provider="anthropic",
            context_window=window,
            supports_tools=True,
            supports_json_schema=True,
            local=False,
            cost_per_input_token=cin / 1e6,
            cost_per_output_token=cout / 1e6,
            tool_protocol="native",
        )
        out.models[name] = AnthropicModel(
            info,
            api_key=key,
            base_url=settings.anthropic_base_url,
            api_version=settings.anthropic_version,
            timeout=settings.request_timeout_s,
            effort=effort,
            cache=settings.anthropic_cache,
        )
    if key and not settings.anthropic_model and not settings.anthropic_small_model:
        out.notes.append(f"{ANTHROPIC_KEY_ENV} is set but QUANTLAB_ANTHROPIC_MODEL is not")

    url = settings.local_base_url or DEFAULT_LOCAL_URL
    local = is_local_url(url, settings.local_trusted_hosts)
    for name in (settings.local_model, settings.local_small_model):
        if not name or name in out.models:
            continue
        if not local:
            out.notes.append(
                f"{name}: endpoint host is not loopback or in QUANTLAB_LOCAL_TRUSTED_HOSTS, "
                "so it is treated as hosted and removed in private mode"
            )
        info = ModelInfo(
            name=name,
            provider="openai_compat",
            context_window=settings.local_context_window,
            supports_tools=settings.local_native_tools,
            supports_json_schema=settings.local_json_schema,
            local=local,
            tool_protocol="native" if settings.local_native_tools else "json_fallback",
        )
        model: ChatModel = OpenAICompatModel(
            info,
            base_url=url,
            api_key=env.get(LOCAL_KEY_ENV) or None,
            timeout=settings.request_timeout_s,
            reasoning_effort=settings.local_reasoning_effort,
        )
        if name == settings.local_model and settings.local_fallback_model:
            model = FailoverModel([model, _local_fallback(settings, env, out.notes)])
        out.models[name] = model
    return out


def _local_fallback(settings: AgentSettings, env: Mapping[str, str], notes: list[str]) -> ChatModel:
    """The server asked when the local model's own server cannot answer."""
    name = str(settings.local_fallback_model)
    url = settings.local_fallback_base_url or DEFAULT_LOCAL_URL
    local = is_local_url(url, settings.local_trusted_hosts)
    if not local:
        notes.append(
            f"{name} (fallback): endpoint host is not loopback or in "
            "QUANTLAB_LOCAL_TRUSTED_HOSTS, so the local model is treated as hosted and "
            "removed in private mode"
        )
    info = ModelInfo(
        name=name,
        provider="openai_compat",
        context_window=settings.local_context_window,
        supports_tools=settings.local_native_tools,
        supports_json_schema=settings.local_json_schema,
        local=local,
        tool_protocol="native" if settings.local_native_tools else "json_fallback",
    )
    return OpenAICompatModel(
        info,
        base_url=url,
        api_key=env.get(LOCAL_KEY_ENV) or None,
        timeout=settings.request_timeout_s,
        reasoning_effort=settings.local_reasoning_effort,
    )


def build_router(
    settings: AgentSettings, *, private: bool, env: Mapping[str, str] | None = None
) -> tuple[Router, list[str]]:
    setup = build_models(settings, env)
    return Router(setup.models, settings.routing or None, private=private), setup.notes


HOW_TO_CONFIGURE = """No language model is configured, so I cannot hold a conversation yet. \
The slash commands still work.

To use a hosted model (Anthropic), set in the environment or in .env:
  ANTHROPIC_API_KEY=...                         (environment only; never stored)
  QUANTLAB_ANTHROPIC_MODEL=<model id from the provider's model list>
  QUANTLAB_ANTHROPIC_INPUT_USD_PER_MTOK=<price>   QUANTLAB_ANTHROPIC_OUTPUT_USD_PER_MTOK=<price>

To use a local model through an OpenAI-compatible endpoint (Ollama by default):
  QUANTLAB_LOCAL_MODEL=<model name installed in the runtime>
  QUANTLAB_LOCAL_BASE_URL=http://localhost:11434/v1   (this is the default)
  QUANTLAB_LOCAL_FALLBACK_MODEL / QUANTLAB_LOCAL_FALLBACK_BASE_URL   (optional: a second
  server, asked only when the first cannot answer)

Using a hosted model sends your conversation, including hypothesis text and result \
summaries, to that provider. QUANTLAB_PRIVATE=true keeps everything local."""
