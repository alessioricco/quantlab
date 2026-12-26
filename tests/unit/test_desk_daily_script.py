# SPDX-FileCopyrightText: 2026 Alessio Ricco
# SPDX-License-Identifier: Apache-2.0
"""scripts/desk_daily.sh, run against a fake quantlab that records its calls."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "desk_daily.sh"

FAKE = """#!/bin/bash
echo "$*" >> "$CALLS"
echo "$PWD" >> "$CALLS.pwd"
if IFS= read -r line; then echo "STDIN:$line" >> "$CALLS"; fi
case "$*" in *broken*|*H-2026-0999*) exit 1 ;; esac
if [ "$1" = ask ]; then  # like quantlab ask: one report folder per answer
  d="$(mktemp -d "$QUANTLAB_HOME/desk/20261212-000000-answer-XXXXXX")"
  printf 'Answer to: %s\nThe middle 80%% runs from 1 to 2.\n' "$2" > "$d/answer.md"
  "$FAKE_QUANTLAB_PYTHON" -c 'import json, sys; json.dump({"status": "answered", "question": {"text": sys.argv[1]}, "instrument": "BTCUSDT", "hypothesis_id": "H-2026-0001", "verdict": "promising", "figures": {}, "live": {"live_id": "L1"}, "answer": "- Answer to: " + sys.argv[1] + "\\n- The middle 80% runs from 1 to 2."}, open(sys.argv[2], "w"))' "$2" "$d/answer.json"
fi
exit 0
"""

# A fake curl: records its arguments and the config it reads on stdin (where the token
# travels), writes a Telegram-like reply to the -o file and prints the HTTP code.
FAKE_CURL = """#!/bin/bash
out=""; args=()
while [ $# -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    -w) shift 2 ;;
    --data-urlencode)
      case "$2" in
        text@*) args+=("text=$(cat "${2#text@}")") ;;
        *) args+=("$2") ;;
      esac
      shift 2 ;;
    *) args+=("$1"); shift ;;
  esac
done
{ echo "ARGS:${args[*]}"; echo "CONFIG:$(cat)"; echo "--"; } >> "$TG_CALLS"
if [ -n "${TG_REJECT_HTML:-}" ] && [[ "${args[*]}" == *parse_mode=HTML* ]]; then
  echo '{"ok":false,"error_code":400,"description":"Bad Request: can not parse entities"}' > "$out"; printf 400; exit 0
fi
if [ -n "${TG_FAIL:-}" ]; then
  echo '{"ok":false,"error_code":401,"description":"Unauthorized"}' > "$out"; printf 401
else
  echo '{"ok":true,"result":{}}' > "$out"; printf 200
fi
"""


def run(
    tmp_path: Path,
    questions: str | None,
    refresh: str = "fdata:binance_spot_1d",
    extra_env: dict[str, str] | None = None,
) -> tuple[int, list[str], str]:
    home = tmp_path / "home"
    (home / "desk").mkdir(parents=True, exist_ok=True)
    if questions is not None:
        (home / "desk" / "questions.txt").write_text(questions)
    fake = tmp_path / "quantlab"
    fake.write_text(FAKE)
    fake.chmod(0o755)
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    (bindir / "curl").write_text(FAKE_CURL)
    (bindir / "curl").chmod(0o755)
    calls = tmp_path / "calls.txt"
    env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "TG_CALLS": str(tmp_path / "telegram.txt"),
        "QUANTLAB_PYTHON": sys.executable,  # the repository's Python, for desk_digest.py
        "FAKE_QUANTLAB_PYTHON": sys.executable,
        "QUANTLAB_HOME": str(home),
        "QUANTLAB_BIN": str(fake),
        "QUANTLAB_DESK_REFRESH": refresh,
        "CALLS": str(calls),
        "FD_DATA_ROOT": "",  # never the real warehouse, whatever the machine's settings
        **(extra_env or {}),
    }
    res = subprocess.run(  # started outside the repository, as systemd and launchd do
        [str(SCRIPT)], env=env, input="y\n", text=True, timeout=60, check=False, cwd=tmp_path
    )
    log = "".join(p.read_text() for p in sorted((home / "logs").glob("desk-daily-*.log")))
    lines = calls.read_text().splitlines() if calls.exists() else []
    return res.returncode, lines, log


def test_refreshes_then_asks_each_question_without_input(tmp_path: Path) -> None:
    code, calls, log = run(
        tmp_path, "# standing questions\nBTC above 100k in 30 days?\n\nSPY volatility next week"
    )
    assert code == 0, log
    assert calls == [
        "data fdata --dataset-id binance_spot_1d",
        "ask BTC above 100k in 30 days? --no-model",
        "ask SPY volatility next week --no-model",
    ]  # no STDIN lines: nothing can answer a registration prompt
    assert "== done (status 0)" in log


def test_refreshes_run_in_the_repository_so_its_env_is_read(tmp_path: Path) -> None:
    # The CLI reads .env from the working directory, and systemd starts the routine in the
    # home folder: without this the warehouse path (FD_DATA_ROOT) in .env is never seen.
    code, _, log = run(
        tmp_path, "BTC next week?", refresh="fdata:binance_spot_1d fdata:yahoo_index_daily"
    )
    assert code == 0, log
    pwds = (tmp_path / "calls.txt.pwd").read_text().splitlines()
    assert pwds[:2] == [str(SCRIPT.parents[1])] * 2


def test_failures_are_logged_and_reported(tmp_path: Path) -> None:
    code, calls, log = run(
        tmp_path,
        "a broken question in 3 days\n",
        refresh="fdata:binance_spot_1d fdata:yahoo_index_daily",
    )
    assert code == 1
    assert calls[:2] == [
        "data fdata --dataset-id binance_spot_1d",
        "data fdata --dataset-id yahoo_index_daily",
    ]
    assert "a new hypothesis needs your yes" in log
    code, calls, log = run(tmp_path / "none", None)
    assert code == 1
    assert "no questions file" in log


def test_a_refresh_entry_can_name_its_dataset(tmp_path: Path) -> None:
    code, calls, log = run(
        tmp_path,
        "q in 1 day\n",
        refresh="fdata:binance_spot_1d fdata:yahoo_index_daily excess:nasdaq_excess_daily",
    )
    assert code == 0, log
    assert calls[:3] == [
        "data fdata --dataset-id binance_spot_1d",
        "data fdata --dataset-id yahoo_index_daily",
        "data excess --dataset-id nasdaq_excess_daily",
    ]


def test_a_day_already_done_is_skipped_so_extra_starts_are_harmless(tmp_path: Path) -> None:
    code, calls, _ = run(tmp_path, "q in 1 day\n")
    assert code == 0
    assert len(calls) == 2
    markers = list((tmp_path / "home" / "logs").glob("desk-daily-*.done"))
    assert len(markers) == 1
    # A second start the same UTC day (login, hourly retry) does nothing.
    code, calls, log = run(tmp_path, "q in 1 day\n")
    assert code == 0
    assert len(calls) == 2
    assert "already done today" in log
    # Forcing it runs again.
    code, calls, _ = run(tmp_path, "q in 1 day\n", extra_env={"QUANTLAB_DESK_FORCE": "1"})
    assert code == 0
    assert len(calls) == 4


def test_a_failed_refresh_leaves_the_day_open_for_a_retry(tmp_path: Path) -> None:
    code, calls, _ = run(tmp_path, "q in 1 day\n", refresh="broken")
    assert code == 1
    assert not list((tmp_path / "home" / "logs").glob("*.done"))
    code, calls, _ = run(tmp_path, "q in 1 day\n")
    assert code == 0
    assert calls[-2:] == ["data fdata --dataset-id binance_spot_1d", "ask q in 1 day --no-model"]


def test_a_question_that_needs_a_yes_does_not_cause_hourly_repeats(tmp_path: Path) -> None:
    # The data was fresh, so retrying cannot help: the day is done, the exit still 1.
    code, _, _log = run(tmp_path, "a broken question\n")
    assert code == 1
    assert list((tmp_path / "home" / "logs").glob("*.done"))


TOKEN = "123456:ABC-def_ghi"


def _conf(tmp_path: Path, text: str, mode: int = 0o600) -> None:
    conf = tmp_path / "home" / "desk" / "notify.conf"
    conf.parent.mkdir(parents=True, exist_ok=True)
    conf.write_text(text)
    conf.chmod(mode)


def _sent(tmp_path: Path) -> list[str]:
    path = tmp_path / "telegram.txt"
    return path.read_text().split("--\n")[:-1] if path.exists() else []


def test_without_a_notify_file_nothing_is_sent(tmp_path: Path) -> None:
    code, _, log = run(tmp_path, "BTC tomorrow\n")
    assert code == 0, log
    assert _sent(tmp_path) == []
    assert "telegram" not in log.lower()


def test_each_answer_is_sent_to_telegram_and_the_token_stays_secret(tmp_path: Path) -> None:
    _conf(
        tmp_path,
        f"# telegram\nTELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_CHAT_ID=-100123\nTELEGRAM_FORMAT=each\n",
    )
    code, _, log = run(tmp_path, "BTC tomorrow\nBTC in a week\n")
    assert code == 0, log
    sent = _sent(tmp_path)
    assert len(sent) == 2
    first, second = sent
    assert "chat_id=-100123" in first
    assert "text=quantlab: BTC tomorrow" in first  # says where it comes from
    assert "Answer to: BTC tomorrow" in first
    assert "The middle 80% runs" in first
    assert "Answer to: BTC in a week" in second
    assert 'link_preview_options={"is_disabled":true}' in first
    # The token travels only in curl's config on stdin, never on the command line or in the log.
    assert f'url = "https://api.telegram.org/bot{TOKEN}/sendMessage"' in first
    assert TOKEN not in first.split("CONFIG:")[0]
    assert TOKEN not in log
    assert log.count("-- telegram: sent") == 2
    # The report folders are still written, as before.
    assert len(list((tmp_path / "home" / "desk").glob("*/answer.md"))) == 2


def test_a_failed_run_sends_a_short_notice(tmp_path: Path) -> None:
    _conf(tmp_path, f"TELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_CHAT_ID=42\n")
    code, _, _log = run(tmp_path, "a broken question\nBTC tomorrow\n")
    assert code == 1
    sent = _sent(tmp_path)
    assert len(sent) == 2  # the answered question, then the notice
    assert "Answer to: BTC tomorrow" in sent[0]
    assert "problems" in sent[1]
    assert "a broken question" in sent[1]
    _conf(
        tmp_path / "quiet",
        f"TELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_CHAT_ID=42\nTELEGRAM_SEND_FAILURES=no\n",
    )
    code, _, _ = run(tmp_path / "quiet", "a broken question\n")
    assert code == 1
    assert _sent(tmp_path / "quiet") == []


def test_a_telegram_error_is_logged_and_fails_the_run_without_leaking(tmp_path: Path) -> None:
    _conf(tmp_path, f"TELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_CHAT_ID=42\nTELEGRAM_SEND_FAILURES=no\n")
    code, _, log = run(tmp_path, "BTC tomorrow\n", extra_env={"TG_FAIL": "1"})
    assert code == 1
    assert "!! telegram: not sent (HTTP 401: Unauthorized)" in log
    assert TOKEN not in log
    # The answer itself is safe in its folder; the day is done (resending is not retried).
    assert list((tmp_path / "home" / "desk").glob("*/answer.md"))


def test_bad_or_exposed_settings_are_refused(tmp_path: Path) -> None:
    # A token that could smuggle curl options is rejected, and nothing is sent.
    _conf(tmp_path, 'TELEGRAM_BOT_TOKEN=123:abc"\nTELEGRAM_CHAT_ID=42\n')
    code, _, log = run(tmp_path, "BTC tomorrow\n")
    assert code == 1
    assert "!! notify.conf: TELEGRAM_BOT_TOKEN does not look like a bot token" in log
    assert _sent(tmp_path) == []
    # A file others can read still works, with a warning.
    _conf(
        tmp_path / "open",
        f"TELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_CHAT_ID=42\nCOLOUR=red\n",
        mode=0o644,
    )
    code, _, log = run(tmp_path / "open", "BTC tomorrow\n")
    assert code == 0, log
    assert "readable by other users" in log
    assert "unknown setting COLOUR" in log
    assert len(_sent(tmp_path / "open")) == 1


def test_a_long_answer_is_cut_to_telegrams_limit(tmp_path: Path) -> None:
    _conf(tmp_path, f"TELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_CHAT_ID=42\nTELEGRAM_FORMAT=each\n")
    code, _, log = run(tmp_path, "BTC " + "very " * 1200 + "long\n")
    assert code == 0, log
    (sent,) = _sent(tmp_path)
    text = sent.split("text=", 1)[1].split(" link_preview_options=")[0]
    assert len(text) <= 4096
    assert text.rstrip().endswith("(cut; the full answer is in its report folder)")


def test_a_named_routine_has_its_own_questions_log_marker_and_chat(tmp_path: Path) -> None:
    desk = tmp_path / "home" / "desk"
    desk.mkdir(parents=True)
    (desk / "questions-equities.txt").write_text("SPY volatility in 30 days\n")
    _conf(tmp_path, f"TELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_CHAT_ID=1\n")
    (desk / "notify-equities.conf").write_text(f"TELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_CHAT_ID=2\n")
    (desk / "notify-equities.conf").chmod(0o600)
    # The daily routine runs first and marks its own day done.
    code, calls, _ = run(tmp_path, "BTC tomorrow\n")
    assert code == 0
    code, calls, _ = run(
        tmp_path,
        None,
        refresh="fdata:yahoo_index_daily",
        extra_env={"QUANTLAB_DESK_ROUTINE": "equities"},
    )
    assert code == 0
    assert calls[-2:] == [
        "data fdata --dataset-id yahoo_index_daily",
        "ask SPY volatility in 30 days --no-model",
    ]
    logs = tmp_path / "home" / "logs"
    assert len(list(logs.glob("desk-daily-*.done"))) == 1
    assert len(list(logs.glob("desk-equities-*.done"))) == 1
    assert "ask: SPY volatility" in next(logs.glob("desk-equities-*.log")).read_text()
    assert "SPY" not in next(logs.glob("desk-daily-*.log")).read_text()
    daily_msg, equities_msg = _sent(tmp_path)
    assert "chat_id=1" in daily_msg
    assert "[daily]" not in daily_msg
    assert "chat_id=2" in equities_msg
    assert "[equities]" in equities_msg
    assert "SPY volatility in 30 days" in equities_msg


def test_a_routine_name_is_checked(tmp_path: Path) -> None:
    code, calls, _ = run(tmp_path, "q\n", extra_env={"QUANTLAB_DESK_ROUTINE": "../evil"})
    assert code == 2
    assert calls == []


def test_a_failed_refresh_asks_nothing_and_notifies_once_a_day(tmp_path: Path) -> None:
    _conf(tmp_path, f"TELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_CHAT_ID=42\n")
    for _ in range(3):  # the hourly retries while the data source is down
        code, calls, log = run(tmp_path, "BTC tomorrow\n", refresh="broken")
        assert code == 1
    assert not any(c.startswith("ask") for c in calls)  # no answers from stale data
    assert "questions not asked" in log
    sent = _sent(tmp_path)
    assert len(sent) == 1  # one notice, not one per hour
    assert "refresh of broken failed" in sent[0]
    # When the source is back, the questions are asked and the day is done.
    code, calls, _ = run(tmp_path, "BTC tomorrow\n")
    assert code == 0
    assert calls[-1] == "ask BTC tomorrow --no-model"
    assert len(_sent(tmp_path)) == 2


def test_hourly_starts_before_the_scheduled_time_do_nothing(tmp_path: Path) -> None:
    early = {"QUANTLAB_DESK_NOT_BEFORE": "07:00", "QUANTLAB_DESK_CLOCK": "01:15"}
    code, calls, log = run(tmp_path, "BTC tomorrow\n", extra_env=early)
    assert code == 0
    assert calls == []
    assert "before 07:00" in log
    assert not list((tmp_path / "home" / "logs").glob("*.done"))
    on_time = {"QUANTLAB_DESK_NOT_BEFORE": "07:00", "QUANTLAB_DESK_CLOCK": "07:00"}
    code, calls, _ = run(tmp_path, "BTC tomorrow\n", extra_env=on_time)
    assert code == 0
    assert calls[-1] == "ask BTC tomorrow --no-model"
    bad = {"QUANTLAB_DESK_NOT_BEFORE": "7am"}
    code, _, _ = run(tmp_path / "bad", "q\n", extra_env=bad)
    assert code == 2


def test_by_default_one_digest_message_summarises_all_answers(tmp_path: Path) -> None:
    _conf(tmp_path, f"TELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_CHAT_ID=42\n")
    code, _, log = run(tmp_path, "BTC tomorrow\nBTC in a week\n")
    assert code == 0, log
    (msg,) = _sent(tmp_path)  # one message, not one per question
    assert "BTC desk" in msg
    assert "BTC tomorrow" in msg
    assert "BTC in a week" in msg
    assert "not investment advice" in msg
    assert "digest: code (no model configured)" in log
    assert log.count("-- telegram: sent") == 1


def test_the_digest_model_must_be_local_and_its_failure_falls_back(tmp_path: Path) -> None:
    _conf(
        tmp_path,
        f"TELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_CHAT_ID=42\n"
        "DIGEST_MODEL=qwen4:35b-a3b-q4_K_M\nDIGEST_URL=https://api.example.com/v1\n",
    )
    code, _, log = run(tmp_path, "BTC tomorrow\nBTC in a week\n")
    assert code == 1
    assert "digest failed" in log
    assert "only a local model" in log
    assert len(_sent(tmp_path)) == 3  # each answer on its own, then the problem notice
    # An unreachable local model is not a failure: code writes the summary instead.
    _conf(
        tmp_path / "down",
        f"TELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_CHAT_ID=42\n"
        "DIGEST_MODEL=qwen4:35b-a3b-q4_K_M\nDIGEST_URL=http://127.0.0.1:9/v1\n",
    )
    code, _, log = run(tmp_path / "down", "BTC tomorrow\n")
    assert code == 0, log
    assert "digest: code (the local model was not reachable" in log
    assert len(_sent(tmp_path / "down")) == 1


def test_digest_settings_are_checked(tmp_path: Path) -> None:
    _conf(
        tmp_path,
        f"TELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_CHAT_ID=42\nTELEGRAM_FORMAT=weekly\nDIGEST_MODEL=a b\n",
    )
    code, _, log = run(tmp_path, "BTC tomorrow\n")
    assert code == 1
    assert "TELEGRAM_FORMAT must be digest or each" in log
    assert "DIGEST_MODEL is not a model name" in log


def test_the_digest_is_sent_formatted_and_plain_if_telegram_refuses_the_format(
    tmp_path: Path,
) -> None:
    _conf(tmp_path, f"TELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_CHAT_ID=42\n")
    code, _, log = run(tmp_path, "BTC tomorrow\n")
    assert code == 0, log
    (msg,) = _sent(tmp_path)
    assert "parse_mode=HTML" in msg
    assert "<b>quantlab: BTC desk" in msg
    # If Telegram rejects the formatting, the same text goes out unformatted.
    _conf(tmp_path / "plain", f"TELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_CHAT_ID=42\n")
    code, _, log = run(tmp_path / "plain", "BTC tomorrow\n", extra_env={"TG_REJECT_HTML": "1"})
    assert code == 0, log
    rejected, plain = _sent(tmp_path / "plain")
    assert "parse_mode=HTML" in rejected
    assert "parse_mode" not in plain
    assert "BTC desk" in plain
    assert "<b>" not in plain
    assert "**" not in plain
    assert "sent as plain text" in log


# A fake desk_digest.py runner: records its arguments and whether it got a key.
FAKE_PY = """#!/bin/bash
{ echo "ARGS:$*"; echo "KEY:${ANTHROPIC_API_KEY:+set}"; } >> "$PY_CALLS"
for a in "$@"; do case "$prev" in --html-out) echo "<b>digest</b>" > "$a";; esac; prev="$a"; done
echo "**digest**"
echo "digest: local model (figures checked)" >&2
"""

KEY = "sk-ant-api03-testtesttest_TEST-1234"


def _fake_python(tmp_path: Path) -> dict[str, str]:
    fake = tmp_path / "fakepy"
    fake.write_text(FAKE_PY)
    fake.chmod(0o755)
    return {"QUANTLAB_PYTHON": str(fake), "PY_CALLS": str(tmp_path / "py.txt")}


def test_the_claude_fallback_gets_the_key_only_when_enabled_and_private(tmp_path: Path) -> None:
    desk = tmp_path / "home" / "desk"
    desk.mkdir(parents=True)
    key_file = desk / "anthropic.key"
    key_file.write_text(KEY + "\n")
    key_file.chmod(0o600)
    env = _fake_python(tmp_path)
    # Off by default: no Claude model, no key.
    _conf(tmp_path, f"TELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_CHAT_ID=42\nDIGEST_MODEL=qwen4:35b\n")
    code, _, log = run(tmp_path, "BTC tomorrow\n", extra_env=env)
    assert code == 0, log
    calls = (tmp_path / "py.txt").read_text()
    assert "--claude-model" not in calls
    assert "KEY:set" not in calls
    # On: the model is named and the key arrives in the environment, nowhere else.
    _conf(
        tmp_path,
        f"TELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_CHAT_ID=42\nDIGEST_MODEL=qwen4:35b\nCLAUDE_FALLBACK=yes\n",
    )
    code, _, log = run(tmp_path, "BTC tomorrow\n", extra_env={**env, "QUANTLAB_DESK_FORCE": "1"})
    assert code == 0, log
    last, storing = (tmp_path / "py.txt").read_text().split("ARGS:")[-2:]
    assert "desk_archive.py" in storing
    assert "KEY:set" not in storing  # only the digest gets the key
    assert "--claude-model claude-opus-5-5" in last
    assert "KEY:set" in last
    assert KEY not in last
    assert KEY not in log
    assert KEY not in (tmp_path / "telegram.txt").read_text()


def test_a_key_file_others_can_read_turns_the_fallback_off(tmp_path: Path) -> None:
    desk = tmp_path / "home" / "desk"
    desk.mkdir(parents=True)
    (desk / "anthropic.key").write_text(KEY)
    (desk / "anthropic.key").chmod(0o644)
    env = _fake_python(tmp_path)
    _conf(tmp_path, f"TELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_CHAT_ID=42\nCLAUDE_FALLBACK=yes\n")
    code, _, log = run(tmp_path, "BTC tomorrow\n", extra_env=env)
    assert code == 1
    assert "anthropic.key is readable by other users; Claude fallback off" in log
    calls = (tmp_path / "py.txt").read_text()
    assert "--claude-model" not in calls
    assert "KEY:set" not in calls
    # A missing key file is reported the same way.
    _conf(
        tmp_path / "nokey",
        f"TELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_CHAT_ID=42\nCLAUDE_FALLBACK=yes\n",
    )
    code, _, log = run(
        tmp_path / "nokey", "BTC tomorrow\n", extra_env=_fake_python(tmp_path / "nokey")
    )
    assert code == 1
    assert "no Claude key" in log


def _shadow(tmp_path: Path, text: str, name: str = "shadow.txt") -> None:
    desk = tmp_path / "home" / "desk"
    desk.mkdir(parents=True, exist_ok=True)
    (desk / name).write_text(text)


def test_shadow_forecasts_are_recorded_after_the_questions_and_not_sent(
    tmp_path: Path,
) -> None:
    # A model whose holdout was inconclusive keeps a forward track record without the
    # desk answering with it (2026-12-12, H-2026-0007).
    _shadow(tmp_path, "# HAR, 30-day BTC volatility\nH-2026-0007\n\n")
    _conf(tmp_path, f"TELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_CHAT_ID=1\n")
    code, calls, log = run(tmp_path, "BTC tomorrow\n")
    assert code == 0, log
    assert calls == [
        "data fdata --dataset-id binance_spot_1d",
        "ask BTC tomorrow --no-model",
        "hypothesis forecast H-2026-0007",
    ]
    assert "-- shadow forecast: H-2026-0007" in log
    (msg,) = _sent(tmp_path)
    assert "H-2026-0007" not in msg  # recorded only, never in the message


def test_a_bad_or_failing_shadow_line_is_a_problem_but_the_day_is_done(tmp_path: Path) -> None:
    _shadow(tmp_path, "H-2026-0007; rm -rf /\nH-2026-0999\nH-2026-0007\n")
    code, calls, log = run(tmp_path, "BTC tomorrow\n")
    assert code == 1
    assert calls[-2:] == ["hypothesis forecast H-2026-0999", "hypothesis forecast H-2026-0007"]
    assert not any("rm" in c for c in calls)
    assert "not a hypothesis ID" in log
    assert "shadow forecast of H-2026-0999 failed" in log
    # Retrying could only resend the answers: the day is done, as for a question.
    assert list((tmp_path / "home" / "logs").glob("*.done"))


def test_no_shadow_forecast_from_stale_data_and_named_routines_have_their_own(
    tmp_path: Path,
) -> None:
    _shadow(tmp_path, "H-2026-0007\n")
    code, calls, _ = run(tmp_path, "BTC tomorrow\n", refresh="broken")
    assert code == 1
    assert not any(c.startswith("hypothesis forecast") for c in calls)
    _shadow(tmp_path / "eq", "H-2026-0012\n", name="shadow-equities.txt")
    (tmp_path / "eq" / "home" / "desk" / "questions-equities.txt").write_text("SPY in 30 days\n")
    code, calls, _ = run(
        tmp_path / "eq",
        None,
        refresh="fdata:yahoo_index_daily",
        extra_env={"QUANTLAB_DESK_ROUTINE": "equities"},
    )
    assert code == 0
    assert calls[-1] == "hypothesis forecast H-2026-0012"


def test_live_signals_are_recorded_after_the_questions_and_not_sent(tmp_path: Path) -> None:
    # The forward record of a timing rule (2026-12-14): its position after each refresh,
    # recorded for later review and never sent as advice.
    _shadow(tmp_path, "# 200-day exit, Nasdaq\nH-2026-0027\n", name="signals.txt")
    _conf(tmp_path, f"TELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_CHAT_ID=1\n")
    code, calls, log = run(tmp_path, "BTC tomorrow\n")
    assert code == 0, log
    assert calls[-1] == "hypothesis signal H-2026-0027"
    assert "-- live signal: H-2026-0027" in log
    (msg,) = _sent(tmp_path)
    assert "H-2026-0027" not in msg


def test_a_bad_or_failing_signal_line_is_a_problem(tmp_path: Path) -> None:
    _shadow(tmp_path, "H-2026-0027 && echo\nH-2026-0999\n", name="signals.txt")
    code, calls, log = run(tmp_path, "BTC tomorrow\n")
    assert code == 1
    assert calls[-1] == "hypothesis signal H-2026-0999"
    assert "not a hypothesis ID" in log
    assert "live signal of H-2026-0999 failed" in log


def _stored(root: Path, routine: str = "daily") -> list[Path]:
    return sorted((root / "spaces" / "quantlab" / "desk" / routine).glob("*"))


def test_each_run_is_stored_in_quantlabs_own_warehouse_space(tmp_path: Path) -> None:
    root = tmp_path / "warehouse"
    (root / "spaces" / "cimento").mkdir(parents=True)
    _conf(tmp_path, f"TELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_CHAT_ID=42\n")
    env = {"FD_DATA_ROOT": str(root)}
    code, _, log = run(tmp_path, "BTC tomorrow\nBTC in a week\n", extra_env=env)
    assert code == 0, log
    (stored,) = _stored(root)
    message = (stored / "message.md").read_text()
    assert message.startswith("**quantlab: BTC desk")
    assert "How past forecasts did" in message
    assert len(list(stored.glob("answers/*/answer.md"))) == 2
    assert len(list(stored.glob("answers/*/answer.json"))) == 2
    assert "quantlab is the only writer" in (root / "spaces/quantlab/README.md").read_text()
    # Nothing else in the warehouse was touched, and no secret was copied.
    assert sorted(p.name for p in root.iterdir()) == ["spaces"]
    assert list((root / "spaces" / "cimento").iterdir()) == []
    assert all(TOKEN not in p.read_text() for p in root.rglob("*") if p.is_file())


def test_reports_are_stored_without_telegram_too(tmp_path: Path) -> None:
    root = tmp_path / "warehouse"
    (root / "spaces").mkdir(parents=True)
    code, _, log = run(tmp_path, "BTC tomorrow\n", extra_env={"FD_DATA_ROOT": str(root)})
    assert code == 0, log
    (stored,) = _stored(root)
    assert not (stored / "message.md").exists()
    assert len(list(stored.glob("answers/*/answer.md"))) == 1


def test_a_store_that_fails_is_a_problem_but_the_message_is_sent(tmp_path: Path) -> None:
    # A folder without spaces/ is not the warehouse (a mirror, a wrong path): not written.
    root = tmp_path / "mirror"
    root.mkdir()
    _conf(tmp_path, f"TELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_CHAT_ID=42\n")
    code, _, log = run(tmp_path, "BTC tomorrow\n", extra_env={"FD_DATA_ROOT": str(root)})
    assert code == 1
    assert "reports not stored" in log
    assert "marked done" in log
    assert list(root.iterdir()) == []
    assert "quantlab: BTC desk" in _sent(tmp_path)[0]


def test_without_a_warehouse_nothing_is_stored_and_the_log_says_so(tmp_path: Path) -> None:
    code, _, log = run(tmp_path, "BTC tomorrow\n")
    assert code == 0, log
    assert "not stored: FD_DATA_ROOT is not set" in log
