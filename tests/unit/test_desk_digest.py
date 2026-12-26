# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""scripts/desk_digest.py: one Telegram message summarising a routine's answers, written
in Markdown by a local model (Claude if the local model is unreachable and the fallback
is on) when its figures pass the grounding check, otherwise by code."""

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

GOOD = (
    "**Volatility (30 days):** 77.3% a year; a typical move about 22.2%.\n"
    "**Tomorrow:** last close 46,963; middle 80% 44,530 to 49,659; chance higher about 51%."
)
LOCAL = "http://127.0.0.1:11434/v1"


def _folder(tmp_path: Path, name: str, question: str, answer: str, hid: str, live: Any) -> Path:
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
            tmp_path, "a", "How volatile will BTC be over the next 30 days?", VOL, "H-2026-0007", 7
        ),
        _folder(tmp_path, "b", "where BTC will be tomorrow", DAY, "H-2026-0008", 8),
    ]


class Recorder:
    """A fake writer: returns ``reply`` (or raises it) and records what it was asked."""

    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def __call__(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def _compose(folders: list[Path], local: Any = None, claude: Any = None) -> tuple[str, str]:
    return digest.compose(folders, local=local, claude=claude)


def test_a_grounded_local_summary_is_used_in_markdown(folders: list[Path]) -> None:
    local = Recorder(GOOD)
    msg, how = _compose(folders, local=local)
    assert how == "local model (figures checked)"
    assert GOOD in msg
    assert msg.startswith("**quantlab: BTC desk, ")  # header and footer are written by code
    assert "not investment advice" in msg
    assert "live forecasts L7, L8" in msg
    ((system, user),) = local.calls
    assert "Markdown" in system
    assert "77.3%" in user
    assert "How much to trust this" not in user  # headlines only


def test_an_invented_figure_falls_back_to_code_without_asking_claude(folders: list[Path]) -> None:
    claude = Recorder(GOOD)
    msg, how = _compose(folders, local=Recorder("Tomorrow BTC should reach 52,000."), claude=claude)
    assert how.startswith("code (the local model's summary failed the figure check: 52,000")
    assert "52,000" not in msg
    assert "Expected volatility: 77.3% a year" in msg
    assert claude.calls == []  # Claude is only for an unreachable local model


def test_claude_writes_it_when_the_local_model_is_unreachable(folders: list[Path]) -> None:
    claude = Recorder(GOOD)
    msg, how = _compose(folders, local=Recorder(OSError("connection refused")), claude=claude)
    assert how == "Claude (figures checked; the local model was not reachable: connection refused)"
    assert GOOD in msg
    assert len(claude.calls) == 1


def test_claude_is_checked_too_and_its_failures_fall_back(folders: list[Path]) -> None:
    down = Recorder(OSError("connection refused"))
    _, how = _compose(folders, local=down, claude=Recorder("BTC will reach 52,000."))
    assert how.startswith("code (Claude's summary failed the figure check")
    _, how = _compose(folders, local=down, claude=Recorder(RuntimeError("refused")))
    assert (
        how
        == "code (the local model was not reachable: connection refused; Claude failed: refused)"
    )
    _, how = _compose(folders, local=down, claude=None)
    assert how == "code (the local model was not reachable: connection refused)"


def test_no_writer_configured_gives_the_code_summary(folders: list[Path]) -> None:
    msg, how = _compose(folders)
    assert how == "code (no model configured)"
    assert "**How volatile will BTC be over the next 30 days?** (L7)" in msg
    assert "- Middle of the distribution: 47,004." in msg
    assert len(msg) <= 4000


def test_markdown_is_rendered_to_telegram_html_safely() -> None:
    html = digest.to_telegram_html(
        "**BTC desk, 2026-12-12**\n\n- range 44,530 to 49,659\n* chance <51% & more\n_estimates_"
    )
    assert html.splitlines() == [
        "<b>BTC desk, 2026-12-12</b>",
        "",
        "• range 44,530 to 49,659",
        "• chance &lt;51% &amp; more",
        "<i>estimates</i>",
    ]
    assert digest.to_telegram_html("a <b>injected</b> tag") == "a &lt;b&gt;injected&lt;/b&gt; tag"


def test_only_a_local_model_url_is_accepted() -> None:
    for url in (
        "https://api.example.com/v1",
        "http://10.0.0.5:11434/v1",
        "http://127.0.0.1.evil.com/v1",
    ):
        with pytest.raises(ValueError, match="local"):
            digest.check_url(url)
    for url in (LOCAL, "http://localhost:11434/v1"):
        digest.check_url(url)


def test_the_cli_prints_markdown_writes_html_and_reports_how(
    folders: list[Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    html = tmp_path / "msg.html"
    code = digest.main(["--html-out", str(html), *[str(f) for f in folders]])
    out = capsys.readouterr()
    assert code == 0
    assert out.out.startswith("**quantlab: BTC desk")
    assert html.read_text().startswith("<b>quantlab: BTC desk")
    assert "digest: code (no model configured)" in out.err
    assert digest.main([]) == 2
    # The Claude fallback needs a key; without one it is reported, not silently skipped.
    code = digest.main(["--claude-model", "claude-opus-5-5", *[str(f) for f in folders]])
    assert code == 0
    assert "no ANTHROPIC_API_KEY" in capsys.readouterr().err


def _past(**kw: Any) -> Any:
    from quantlab.research.lookback import LookBack, PastForecast

    top = {k: kw.pop(k) for k in ("n", "n_inside", "first_due") if k in kw}
    kind = kw.pop("kind", "quantile")
    latest = PastForecast(live_id=5, made_from="2026-12-25", outcome_on="2026-12-26", **kw)
    return LookBack(kind=kind, latest=latest if kw else None, **top)


def test_the_look_back_compares_each_horizon_with_what_happened() -> None:
    ranged = _past(low=48000.4, high=52000.0, outcome_price=49907.1, inside=True, n=13, n_inside=10)
    assert digest.look_back_line(1, ranged) == (
        "- **Last day** (2026-12-25 to 2026-12-26): forecast range 48,000 to 52,000; "
        "closed at 49,907, inside. So far 10 of 13 inside (80% expected)."
    )
    missed = _past(low=48000.0, high=49000.0, outcome_price=49907.1, inside=False, n=1, n_inside=0)
    assert "closed at 49,907, above the range." in digest.look_back_line(7, missed)
    assert digest.look_back_line(7, missed).startswith("- **Last week** (")
    low = _past(low=50000.0, high=51000.0, outcome_price=49907.1, inside=False, n=1, n_inside=0)
    assert "below the range" in digest.look_back_line(7, low)
    vol = _past(kind="volatility", forecast_volatility=0.741, realised_volatility=0.688, n=1)
    assert digest.look_back_line(7, vol) == (
        "- **Last week, volatility** (2026-12-25 to 2026-12-26): forecast 74.1% a year; "
        "it was 68.8%, lower."
    )
    none = _past(first_due="2027-01-11", n=0, n_inside=0)
    assert digest.look_back_line(30, none) == (
        "- **Last month**: no outcome yet; the first is due about 2027-01-11."
    )


def test_the_look_back_is_kept_when_a_long_summary_is_cut(folders: list[Path]) -> None:
    line = "- **Last month**: no outcome yet; the first is due about 2027-01-11."
    msg, _ = digest.compose(folders, local=None, claude=None, look_back=[line])
    assert msg.index("**How past forecasts did**") < msg.index(line) < msg.index("How far to trust")
    data = json.loads((folders[0] / "answer.json").read_text())
    data["answer"] = "\n".join(["- a long line of figures"] * 400)
    (folders[0] / "answer.json").write_text(json.dumps(data))
    msg, _ = digest.compose(folders, local=None, claude=None, look_back=[line])
    assert len(msg) <= 4000
    assert line in msg
    assert "(cut)" in msg


def test_a_failed_look_back_is_said_and_does_not_stop_the_message(
    folders: list[Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QUANTLAB_HOME", str(tmp_path / "empty"))  # no such hypotheses
    assert digest.main(["--look-back", *[str(f) for f in folders]]) == 0
    out = capsys.readouterr()
    assert "could not be read" in out.out
    assert "look-back:" in out.err
