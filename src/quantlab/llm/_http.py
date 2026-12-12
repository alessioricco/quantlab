# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Shared HTTP plumbing for the provider adapters: one POST with bounded retries."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx

from quantlab.llm.port import ModelError

Sleep = Callable[[float], None]


def no_sleep(_: float) -> None:
    return None


def post_json(
    client: httpx.Client,
    url: str,
    *,
    headers: dict[str, str],
    body: dict[str, Any],
    provider: str,
    parse_error: Callable[[httpx.Response], ModelError],
    max_retries: int = 2,
    sleep: Sleep = no_sleep,
) -> dict[str, Any]:
    """POST ``body`` and return the decoded JSON object, or raise ``ModelError``.

    Retries only errors the provider marks as transient. Header values (which hold the
    key) never appear in an error message.
    """
    attempt = 0
    while True:
        err: ModelError
        try:
            resp = client.post(url, headers=headers, json=body)
        except httpx.TimeoutException:
            err = ModelError(
                f"{provider}: request timed out", kind="timeout", retryable=True, provider=provider
            )
        except httpx.HTTPError as exc:
            err = ModelError(
                f"{provider}: could not reach the endpoint ({type(exc).__name__})",
                kind="connection",
                retryable=True,
                provider=provider,
            )
        else:
            if resp.status_code < 400:
                try:
                    data = resp.json()
                except ValueError as exc:
                    raise ModelError(
                        f"{provider}: response was not JSON",
                        kind="bad_response",
                        status=resp.status_code,
                        provider=provider,
                    ) from exc
                if not isinstance(data, dict):
                    raise ModelError(
                        f"{provider}: response was not a JSON object",
                        kind="bad_response",
                        status=resp.status_code,
                        provider=provider,
                    )
                return data
            err = parse_error(resp)
        if not err.retryable or attempt >= max_retries:
            raise err
        attempt += 1
        sleep(min(2.0**attempt, 30.0))
