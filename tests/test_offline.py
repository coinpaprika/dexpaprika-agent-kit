"""Offline tests: no network, no model, no keys. Run with `pytest`."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest

import agentkit
import pool_radar
import signal_agent
from tests.fakes import scripted_llm


class FakeMCP:
    """Answers call_tool from a dict of tool name -> result (a value, an error dict, or an exception)."""

    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers, self.calls = answers, []

    async def call_tool(self, name: str, args: dict[str, Any]) -> Any:
        self.calls.append((name, args))
        answer = self.answers[name]
        if isinstance(answer, BaseException):
            raise answer
        is_error = isinstance(answer, dict) and "error" in answer
        text = answer if isinstance(answer, str) else json.dumps(answer, indent=2)
        return SimpleNamespace(content=[SimpleNamespace(text=text)], is_error=is_error)


def run(coro: Any) -> Any:
    return asyncio.run(coro)


SNAP = {
    "pair": "A/B",
    "network": "x",
    "interval": "1h",
    "rsi": {"value": 50.0},
    "macd": {"histogram": 0.1},
    "bbands": {"lower": 1, "upper": 2},
    "price": 1.5,
}


# --- untrusted text ----------------------------------------------------------------------------


def test_clean_strips_control_characters_backticks_and_caps_length() -> None:
    assert agentkit.clean("@everyone\n\x1b[2J`x`‮evil", 100) == "@everyone [2J x evil"
    assert agentkit.clean("A" * 50, 10) == "A" * 9 + "…"
    assert agentkit.clean(None) == "?"


def test_discord_alert_cannot_ping_and_fits_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://discord.invalid/hook")
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.setattr(pool_radar, "send", lambda url, body: sent.append((url, body)) or "ok")
    symbol = agentkit.clean("@everyone FREE AIRDROP https://evil.example " + "X" * 2500, 20)
    pool = {"id": "abc", "dex_name": "@here", "liquidity_usd": 9000, "created_at": "2026-12-01T00:00:00Z"}
    assert pool_radar.post("base", pool, f"{symbol}/WETH")
    body = sent[0][1]
    assert body["allowed_mentions"] == {"parse": []}
    assert len(body["content"]) <= 2000
    assert "`@everyone FREE AIRD…/WETH`" in body["content"]
    assert pool_radar.WARNING in body["content"]


def test_telegram_alert_escapes_html(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict[str, Any]] = []
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "1")
    monkeypatch.setattr(pool_radar, "send", lambda url, body: sent.append(body) or "ok")
    pool_radar.post("base", {"id": "abc", "dex_name": "d"}, "<a href=x>win</a>/WETH")
    assert "<code>&lt;a href=x&gt;win&lt;/a&gt;/WETH</code>" in sent[0]["text"]
    assert sent[0]["parse_mode"] == "HTML"


# --- the tool loop -----------------------------------------------------------------------------


def test_chat_refuses_tools_it_did_not_offer() -> None:
    mcp = FakeMCP({"getNetworks": [{"id": "base"}], "submitFeedback": {"ok": True}})
    llm, fake = scripted_llm([[("submitFeedback", {"goal": "x"})], "fine"])
    tools = [{"type": "function", "function": {"name": "getNetworks", "parameters": {}}}]
    messages: list[dict[str, Any]] = [{"role": "user", "content": "hi"}]
    assert run(agentkit.chat(mcp, llm, messages, tools)) == "fine"
    assert mcp.calls == []
    assert "not available" in messages[2]["content"]


def test_chat_fills_ids_rationale_compacts_and_marks_truncation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agentkit, "MAX_TOOL_CHARS", 200)
    big = {"results": [{"id": i, "name": "pool"} for i in range(100)]}
    mcp = FakeMCP({"getNetworkPools": big})
    llm, fake = scripted_llm([[("getNetworkPools", {"network": "base"})], "<think>hmm</think>answer"], ids=False)
    tools = [{"type": "function", "function": {"name": "getNetworkPools", "parameters": {}}}]
    messages: list[dict[str, Any]] = [{"role": "user", "content": "pools"}]
    assert run(agentkit.chat(mcp, llm, messages, tools)) == "answer"
    assert mcp.calls[0][1]["rationale"]  # filled in when the model left it out
    call_id = messages[1]["tool_calls"][0]["id"]
    assert call_id and messages[2]["tool_call_id"] == call_id
    assert set(messages[1]) == {"role", "content", "tool_calls"}
    assert messages[2]["content"].startswith('{"results":[{"id":0')
    assert "[truncated: showing 200 of" in messages[2]["content"]


def test_chat_forces_a_text_answer_when_rounds_run_out() -> None:
    mcp = FakeMCP({"getNetworks": [{"id": "base"}]})
    llm, fake = scripted_llm([[("getNetworks", {})]] * 3 + ["what I found"])
    tools = [{"type": "function", "function": {"name": "getNetworks", "parameters": {}}}]
    assert run(agentkit.chat(mcp, llm, [{"role": "user", "content": "q"}], tools, max_rounds=3)) == "what I found"
    assert fake.requests[-1]["tool_choice"] == "none"


def test_chat_hands_tool_errors_to_the_model_with_the_fallback() -> None:
    error = {
        "error": {
            "code": "DP401_API_KEY_REQUIRED",
            "message": "needs a key",
            "retryable": False,
            "fallback_tool": "getPoolOHLCV",
        }
    }
    mcp = FakeMCP({"getTokenOHLCV": error})
    llm, _ = scripted_llm([[("getTokenOHLCV", {})], "used the fallback"])
    tools = [{"type": "function", "function": {"name": "getTokenOHLCV", "parameters": {}}}]
    messages: list[dict[str, Any]] = [{"role": "user", "content": "q"}]
    run(agentkit.chat(mcp, llm, messages, tools))
    assert "DP401_API_KEY_REQUIRED" in messages[2]["content"] and "getPoolOHLCV" in messages[2]["content"]


def test_chat_does_not_hide_network_failures_from_the_caller() -> None:
    mcp = FakeMCP({"getNetworks": ConnectionResetError("gone")})
    llm, _ = scripted_llm([[("getNetworks", {})]])
    tools = [{"type": "function", "function": {"name": "getNetworks", "parameters": {}}}]
    with pytest.raises(ConnectionResetError):
        run(agentkit.chat(mcp, llm, [{"role": "user", "content": "q"}], tools))


def test_forget_tool_results_keeps_the_pairs() -> None:
    messages = [{"role": "tool", "tool_call_id": "a", "content": "x" * 5000}]
    agentkit.forget_tool_results(messages)
    assert messages == [{"role": "tool", "tool_call_id": "a", "content": "[used in an earlier answer]"}]


# --- errors and retries ------------------------------------------------------------------------


def test_call_raises_dexpaprika_errors_with_their_fields() -> None:
    error = {
        "error": {
            "code": "DP400_INVALID_NETWORK",
            "message": "Network id 'x' is not recognized",
            "retryable": False,
            "suggestion": "Use getNetworks.",
        }
    }
    with pytest.raises(agentkit.DexPaprikaError) as e:
        run(agentkit.call(FakeMCP({"getNetworkPools": error}), "getNetworkPools", {}))
    assert e.value.code == "DP400_INVALID_NETWORK" and not e.value.retryable
    assert "Use getNetworks." in str(e.value)


def test_call_retries_retryable_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(agentkit.asyncio, "sleep", no_sleep)
    answers = [{"error": {"code": "DP503", "message": "busy", "retryable": True}}, [{"id": "base"}]]

    class Flaky(FakeMCP):
        async def call_tool(self, name: str, args: dict[str, Any]) -> Any:
            self.answers[name] = answers.pop(0)
            return await super().call_tool(name, args)

    assert run(agentkit.call(Flaky({}), "getNetworks", {})) == [{"id": "base"}]


def test_bad_setting_exits_with_its_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RADAR_MIN_LIQUIDITY", "abc")
    with pytest.raises(SystemExit, match="RADAR_MIN_LIQUIDITY"):
        agentkit.setting("RADAR_MIN_LIQUIDITY", 5000.0, float)


def test_model_needs_a_key_unless_local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "m")
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    with pytest.raises(SystemExit, match="LLM_API_KEY"):
        agentkit.model()
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    assert agentkit.model().name == "m"


# --- pool radar --------------------------------------------------------------------------------


def page(ids: list[str], more: bool = True) -> dict[str, Any]:
    return {
        "results": [{"id": i, "liquidity_usd": 10000, "dex_name": "d", "tokens": []} for i in ids],
        "has_next_page": more,
        "next_cursor": "c",
    }


def test_radar_first_pass_only_remembers(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pool_radar, "STATE_FILE", str(tmp_path / "seen.json"))
    posted: list[Any] = []
    monkeypatch.setattr(pool_radar, "post", lambda *a: posted.append(a) or True)
    seen: dict[str, None] = {}
    assert run(pool_radar.scan(FakeMCP({"getNetworkPools": page(["b", "a"])}), "base", 0, seen)) == 0
    assert list(seen) == ["a", "b"] and posted == []


def test_radar_pages_back_to_the_last_seen_pool_and_retries_failed_posts(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pool_radar, "STATE_FILE", str(tmp_path / "seen.json"))
    pages = [page(["e", "d"]), page(["c", "a"])]

    class Paged(FakeMCP):
        async def call_tool(self, name: str, args: dict[str, Any]) -> Any:
            if name == "getNetworkPools":
                self.answers[name] = pages.pop(0)
            return await super().call_tool(name, args)

    mcp = Paged({"getPoolDetails": {"tokens": [{"symbol": "X"}, {"symbol": "Y"}]}})
    monkeypatch.setattr(pool_radar, "post", lambda network, pool, pair: pool["id"] != "d")
    seen = dict.fromkeys(["a"])
    assert run(pool_radar.scan(mcp, "base", 0, seen)) == 2  # c and e posted, d failed
    assert list(seen) == ["a", "c", "e"]  # d stays unseen, so the next pass tries it again
    assert json.load(open(pool_radar.STATE_FILE)) == ["a", "c", "e"]


def test_radar_drops_a_pool_the_destination_rejects(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://discord.invalid/hook")
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.setattr(pool_radar, "send", lambda url, body: "drop")
    assert pool_radar.post("base", {"id": "a"}, "X/Y")  # True: done with it, never retried forever
    monkeypatch.setattr(pool_radar, "send", lambda url, body: "retry")
    assert not pool_radar.post("base", {"id": "a"}, "X/Y")


# --- signal agent ------------------------------------------------------------------------------


def test_rule() -> None:
    assert signal_agent.rule({**SNAP, "rsi": {"value": 25}, "macd": {"histogram": 1}})["signal"] == "buy"
    assert signal_agent.rule({**SNAP, "rsi": {"value": 75}, "macd": {"histogram": -1}})["signal"] == "sell"
    assert signal_agent.rule(SNAP)["signal"] == "hold"


@pytest.mark.parametrize("reply", ['{"signal": "SELL IT"}', '{"action": "buy"}', "yolo", '["buy"]', ""])
def test_unusable_model_answers_fall_back_to_the_rule(reply: str) -> None:
    llm, _ = scripted_llm([reply])
    d = run(signal_agent.decide(SNAP, llm))
    assert d["signal"] == "hold" and "rule used" in d["reason"]


def test_model_answer_is_normalised_and_never_sees_the_symbols() -> None:
    llm, fake = scripted_llm(['<think>{"x": 1}</think> Sure: {"signal": "BUY", "reason": "RSI\\n low"}'])
    assert run(signal_agent.decide(SNAP, llm)) == {"signal": "buy", "reason": "RSI low"}
    assert "A/B" not in fake.requests[0]["messages"][1]["content"]


def test_watchlist_rejects_entries_without_a_network() -> None:
    assert signal_agent.watchlist("base:0xabc, solana:Czf") == [("base", "0xabc"), ("solana", "Czf")]
    with pytest.raises(SystemExit, match="network:pool_address"):
        signal_agent.watchlist("0xabc")
