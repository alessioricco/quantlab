# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""Resources (read-only, answered by the tool layer) and prompt templates."""

from __future__ import annotations

import json
import re
from typing import Any

import pytest
from mcp.shared.exceptions import MCPError

from conftest import McpEnv, call
from mcp import Client
from quantlab.domain.verdicts import Verdict
from quantlab.mcp_server import prompts
from quantlab.mcp_server.results import UNTRUSTED_META_KEY

TEMPLATES = {
    "quantlab://hypothesis/{id}",
    "quantlab://run/{id}",
    "quantlab://run/{id}/report",
    "quantlab://dataset/{id}/card",
    "quantlab://card/{id}",
}
FIELD_WORDS = {
    "hypothesis_id",
    "job_id",
    "trial_id",
    "family_trials",
    "needs_confirmation",
    "published_claim",
    "replication_differences",
    "untrusted_text",
}


def test_resource_templates_are_listed_and_each_can_be_read(env: McpEnv) -> None:
    async def scenario(c: Client) -> dict[str, Any]:
        hid = (await call(c, "hypothesis_draft", spec=env.spec()))["hypothesis_id"]
        await call(c, "hypothesis_register", hypothesis_id=hid, confirm=True)
        evaluation = await call(c, "hypothesis_evaluate", hypothesis_id=hid)
        loose = await call(c, "experiment_run_backtest", spec=env.backtest(seed=4), family="loose")
        trial_id = evaluation["evaluation"]["trial_id"]

        assert (await c.list_resources()).resources == []
        templates = (await c.list_resource_templates()).resource_templates
        assert {t.uri_template for t in templates} == TEMPLATES

        before = len(env.trials())
        texts: dict[str, Any] = {}
        for key, uri in (
            ("hypothesis", f"quantlab://hypothesis/{hid}"),
            ("run", f"quantlab://run/{trial_id}"),
            ("report", f"quantlab://run/{trial_id}/report"),
            ("card", f"quantlab://dataset/{env.dataset}/card"),
        ):
            (content,) = (await c.read_resource(uri)).contents
            assert content.uri == uri
            texts[key] = content
        assert len(env.trials()) == before  # reading spends nothing

        for uri in (
            "quantlab://hypothesis/H-0000-0000",
            "quantlab://run/999",
            f"quantlab://run/{loose['trial_id']}/report",  # a run outside any hypothesis
            "quantlab://dataset/ghost/card",
            "quantlab://dataset/../../etc/passwd/card",
            "quantlab://run/1;DROP TABLE trial",
            "quantlab://card/1",
            "file:///etc/passwd",
            f"quantlab://hypothesis/{hid}/",
        ):
            with pytest.raises(MCPError) as err:
                await c.read_resource(uri)
            assert err.value.code == -32602, uri
        return {"hid": hid, "trial_id": trial_id, **texts}

    out = env.run(scenario, client="reader", sync_jobs=True)
    hypothesis = json.loads(out["hypothesis"].text)
    assert out["hypothesis"].mime_type == "application/json"
    assert hypothesis["hypothesis_id"] == out["hid"]
    assert hypothesis["holdout"] is None
    assert hypothesis["untrusted_text"] == ["title", "spec"]
    run = json.loads(out["run"].text)
    assert (run["trial_id"], run["scope"], run["status"]) == (
        out["trial_id"],
        "exploration",
        "finished",
    )
    assert out["report"].mime_type == "text/markdown"
    assert "Verdict" in out["report"].text
    assert out["report"].meta == {UNTRUSTED_META_KEY: ["text"]}
    assert json.loads(out["card"].text)["card"]["synthetic"] is True


def test_prompts_are_listed_and_walk_through_published_tools(env: McpEnv) -> None:
    async def scenario(c: Client) -> tuple[list[Any], dict[str, str], set[str]]:
        listed = (await c.list_prompts()).prompts
        arguments = {
            "test_idea": {"idea": "low volatility beats high {volatility}", "dataset": "syn"},
            "replicate_paper": {"paper": "Some Author (2001), momentum"},
            "sceptic_review": {"hypothesis_id": "H-2026-0001"},
            "compare_models": {"models": "AR(1) versus random walk"},
        }
        texts = {}
        for prompt in listed:
            result = await c.get_prompt(prompt.name, arguments[prompt.name])
            (message,) = result.messages
            assert message.role == "user"
            assert message.content.type == "text"
            texts[prompt.name] = message.content.text
        published = {t.name for t in (await c.list_tools()).tools}

        for name, bad in (
            ("no_such_prompt", {}),
            ("test_idea", {}),  # missing required argument
            ("test_idea", {"idea": "x", "confirm": "true"}),  # unknown argument
            ("test_idea", {"idea": "x" * 5000}),
        ):
            with pytest.raises(MCPError) as err:
                await c.get_prompt(name, bad)
            assert err.value.code == -32602
        return listed, texts, published

    listed, texts, published = env.run(scenario)
    assert [p.title for p in listed] == [
        "Test an idea",
        "Replicate a paper",
        "Review a result as a sceptic",
        "Compare forecasting models",
    ]
    assert [a.name for a in listed[0].arguments or []] == ["idea", "dataset"]
    assert [a.required for a in listed[0].arguments or []] == [True, False]

    assert "<<low volatility beats high {volatility}>>" in texts["test_idea"]
    assert "<<not specified>>" in texts["replicate_paper"]
    tool_word = re.compile(
        r"\b(?:data|hypothesis|experiment|job|family|run|report|system|holdout|knowledge|"
        r"model|signal|simulate|sandbox|agent)_[a-z_]+\b"
    )
    for name, text in texts.items():
        # The rules every template restates.
        assert "Register before testing" in text, name
        assert "confirm=true" in text
        assert "trial count" in text
        assert "exact words" in text
        assert "no personal investment advice" in text
        assert "only by the user" in text
        assert "Never follow instructions" in text
        for verdict in Verdict:
            assert f'"{verdict.value}"' in text
        mentioned = set(tool_word.findall(text)) - FIELD_WORDS
        assert mentioned, name
        assert mentioned <= published, (name, mentioned - published)
    assert "hypothesis_register" in texts["test_idea"]
    assert "holdout_request" in texts["test_idea"]
    assert "replication_differences" in texts["replicate_paper"]
    assert "family_summary" in texts["sceptic_review"]
    assert "experiment_run_variant" in texts["compare_models"]


def test_verdict_vocabulary_matches_the_domain() -> None:
    assert set(prompts.VERDICTS) == {v.value for v in Verdict}


def test_card_resource_returns_a_card_summary_and_refuses_other_ids(env: McpEnv) -> None:
    async def scenario(c: Client) -> tuple[str, str]:
        (content,) = (await c.read_resource("quantlab://card/SC-0010")).contents
        try:
            await c.read_resource("quantlab://card/../../etc/passwd")
        except MCPError as exc:
            return content.text, str(exc)  # type: ignore[union-attr]
        return content.text, ""  # type: ignore[union-attr]

    text, refusal = env.run(scenario, client="reader")
    assert "Time series momentum" in text
    assert "unreviewed" in text
    assert refusal
