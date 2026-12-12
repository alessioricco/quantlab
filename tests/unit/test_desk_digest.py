# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""scripts/desk_digest.py: one Telegram message summarising a routine's answers, worded
by a local model when its figures pass the grounding check, otherwise by code."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "desk_digest.py"
_spec = importlib.util.spec_from_file_location("desk_digest", SCRIPT)
assert _spec is not None
assert _spec.loader is not None
digest: Any = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(digest)

VOL = """**BTCUSDT, 30 days ahead** (the next 30 daily bars after 2026-12-12)

- Expected volatility: 77.3% a year.
- A typical move over the 30 days (one standard deviation) is about 22.2%, up or down.

**How much to trust this**

- Tested on past data as hypothesis H-2026-0007: verdict "promising". The tested model's forecasts scored 37.1% better than the simple one (95% interval 18.3% to 48.7%, run T000034).

A research estimate from past data (live forecast L7), not a prediction and not investment advice.
Full report: /x/desk/a/report.md"""

DAY = """**BTCUSDT, 1 days ahead** (the next 1 daily bars after 2026-12-12)

- Last close 46,963. In 1 days the middle 80% of outcomes runs from 44,530 to 49,659 (-5.2% to +5.7%).
- Middle of the distribution: 47,004.
- Chance it ends higher than now: about 51%.

**How much to trust this**

- Tested on past data as hypothesis H-2026-0008: verdict "promising".

A research estimate from past data (live forecast L8), not a prediction and not investment advice.
Full report: /x/desk/b/report.md"""


def _folder(tmp_path: Path, name: str, question: str, answer: str, hid: str, live: str) -> Path:
    folder = tmp_path / name
    folder.mkdir()
    (folder / "answer.json").write_text(
        json.dumps(
            {
                "status": "answered",
                "question": {"text": question},
                "instrument": "BTCUSDT",
                "hypothesis_id": hid,
                "verdict": "promising",
                "figures": {"last_close": 46963.0},
                "live": {"live_id": live},
                "answer": answer,
            }
        )
    )
    return folder


@pytest.fixture
def folders(tmp_path: Path) -> list[Path]:
    return [
        _folder(
            tmp_path,
            "a",
            "How volatile will BTC be over the next 30 days?",
            VOL,
            "H-2026-0007",
            "L7",
        ),
        _folder(tmp_path, "b", "where BTC will be tomorrow", DAY, "H-2026-0008", "L8"),
    ]


def _model(reply: str) -> Any:
    calls: list[dict[str, Any]] = []

    def post(url: str, payload: dict[str, Any]) -> str:
        calls.append({"url": url, "payload": payload})
        return reply

    post.calls = calls  # type: ignore[attr-defined]
    return post


def test_a_grounded_model_summary_is_used(folders: list[Path]) -> None:
    reply = (
        "30-day volatility: 77.3% a year; a typical move about 22.2%.\n"
        "Tomorrow: last close 46,963; middle 80% 44,530 to 49,659; chance higher about 51%."
    )
    post = _model(reply)
    msg, how = digest.compose(
        folders, model="qwen4:35b-a3b-q4_K_M", url="http://127.0.0.1:11434/v1", post=post
    )
    assert how == "model qwen4:35b-a3b-q4_K_M (figures checked)"
    assert reply in msg
    assert msg.startswith("BTC desk")  # the header is written by code, not the model
    assert "report folders" in msg
    assert "not investment advice" in msg.lower()
    (call,) = post.calls
    assert call["url"] == "http://127.0.0.1:11434/v1/chat/completions"
    assert call["payload"]["model"] == "qwen4:35b-a3b-q4_K_M"
    assert call["payload"]["temperature"] == 0
    # The model sees the headline figures, not the trust section.
    user = call["payload"]["messages"][-1]["content"]
    assert "77.3%" in user
    assert "How much to trust this" not in user


def test_an_invented_figure_falls_back_to_the_code_summary(folders: list[Path]) -> None:
    post = _model("30-day volatility: 77.3% a year. Tomorrow BTC should reach 52,000.")
    msg, how = digest.compose(folders, model="m", url="http://127.0.0.1:11434/v1", post=post)
    assert how.startswith("code (the model's summary failed the figure check: 52,000")
    assert "52,000" not in msg
    assert "Expected volatility: 77.3% a year" in msg
    assert "Last close 46,963" in msg


def test_a_wrong_verdict_or_banned_wording_falls_back(folders: list[Path]) -> None:
    for reply in (
        "H-2026-0007 is supported: volatility 77.3% a year.",
        "The model works: volatility 77.3% a year.",
    ):
        _, how = digest.compose(
            folders, model="m", url="http://127.0.0.1:11434/v1", post=_model(reply)
        )
        assert how.startswith("code (the model's summary failed the figure check"), reply


def test_an_unavailable_model_or_none_configured_falls_back(folders: list[Path]) -> None:
    def broken(url: str, payload: dict[str, Any]) -> str:
        raise OSError("connection refused")

    msg, how = digest.compose(folders, model="m", url="http://127.0.0.1:11434/v1", post=broken)
    assert how == "code (the model was not reachable: connection refused)"
    assert "Expected volatility: 77.3% a year" in msg
    msg2, how2 = digest.compose(folders, model="", url="", post=broken)
    assert how2 == "code (no model configured)"
    assert msg2 == msg


def test_the_code_summary_lists_each_question_and_its_headline(folders: list[Path]) -> None:
    msg, _ = digest.compose(folders, model="", url="", post=_model(""))
    assert "How volatile will BTC be over the next 30 days?" in msg
    assert "where BTC will be tomorrow" in msg
    assert "Middle of the distribution: 47,004" in msg
    assert "**" not in msg  # plain text for Telegram
    assert "L7" in msg
    assert "L8" in msg
    assert len(msg) <= 4000


def test_only_a_local_model_is_accepted() -> None:
    for url in (
        "https://api.example.com/v1",
        "http://10.0.0.5:11434/v1",
        "http://127.0.0.1.evil.com/v1",
    ):
        with pytest.raises(ValueError, match="local"):
            digest.check_url(url)
    for url in ("http://127.0.0.1:11434/v1", "http://localhost:11434/v1"):
        digest.check_url(url)


def test_the_cli_prints_the_message_and_reports_how(
    folders: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    code = digest.main([str(f) for f in folders])
    out = capsys.readouterr()
    assert code == 0
    assert out.out.startswith("BTC desk")
    assert "digest: code (no model configured)" in out.err
    assert digest.main([]) == 2


def test_live_forecast_numbers_are_shown_as_their_ids(tmp_path: Path) -> None:
    folder = _folder(tmp_path, "c", "where BTC will be tomorrow", DAY, "H-2026-0008", "L8")
    data = json.loads((folder / "answer.json").read_text())
    data["live"] = {"live_id": 12}  # as the desk stores it
    (folder / "answer.json").write_text(json.dumps(data))
    msg, _ = digest.compose([folder], model="", url="")
    assert "(L12)" in msg
    assert "live forecasts L12)" in msg
