"""signal-agent: paper trading signals from RSI, MACD and Bollinger Bands.

For each pool on the watchlist it reads three indicators that DexPaprika computes server-side,
plus the latest price, and asks the model for buy, sell or hold with a reason. Without a model,
or when the model fails or answers out of format, it applies a plain rule instead, so every pool
gets an answer.

This is an example of wiring indicators into an agent. It places no orders and is not
trading advice.

    python signal_agent.py
    SIGNAL_POOLS="ethereum:0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640" python signal_agent.py

Settings (environment or .env):
    SIGNAL_POOLS      comma-separated network:pool_address pairs (default: two large pools)
    SIGNAL_INTERVAL   candle interval for the indicators, default 1h
"""

import json
import math
import os
from typing import Any

from mcp.shared.exceptions import MCPError
from openai import APIError, BadRequestError

from agentkit import (
    LLM,
    NETWORK_ERRORS,
    SETTLE,
    DexPaprikaError,
    Tools,
    call,
    clean,
    dexpaprika,
    explain,
    model,
    root_cause,
    run,
    setting,
    strip_thinking,
)

DEFAULT_POOLS = (
    "ethereum:0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640,"  # USDC/WETH, Uniswap V3
    "solana:Czfq3xZZDmsdGdUyrNLtRhGc47cXcZtLG4crryfu44zE"  # SOL/USDC, Orca
)
SIGNALS = {"buy", "sell", "hold"}
# The fields each indicator must have before a signal is worth computing.
NEEDED = {"rsi": ("value",), "macd": ("histogram",), "bbands": ("lower", "upper")}

SYSTEM = """You turn technical indicators for one DEX pool into a paper trading signal.
Reply with JSON only: {"signal": "buy" | "sell" | "hold", "reason": "<one sentence of at most 25 words>"}.
Use only the numbers given. Mixed or weak evidence means hold."""

# Anything one pool's data or one failed call can raise. One bad pool should not stop the rest.
POOL_ERRORS = (DexPaprikaError, MCPError, *NETWORK_ERRORS, ValueError, KeyError, TypeError, AttributeError, IndexError)


def is_number(v: Any) -> bool:
    """A real, finite number: not a bool, not NaN, not infinity."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def watchlist(spec: str) -> list[tuple[str, str]]:
    """Parse SIGNAL_POOLS, or exit with one line saying which entry is wrong."""
    pools = []
    for item in filter(None, (p.strip() for p in spec.split(","))):
        network, _, address = item.partition(":")
        if not network or not address:
            raise SystemExit(f"SIGNAL_POOLS entry {item!r} should look like network:pool_address.")
        pools.append((network.strip(), address.strip()))
    return pools


async def snapshot(mcp: Tools, network: str, pool: str, interval: str) -> dict[str, Any]:
    """The latest indicator values and price for one pool, in one small dict."""
    why = f"Signal agent reading {interval} indicators for a watchlist pool."
    detail = await call(mcp, "getPoolDetails", {"network": network, "pool_address": pool, "rationale": why})
    out: dict[str, Any] = {
        "pair": "/".join(clean(t.get("symbol"), 20) for t in detail.get("tokens", [])),
        "network": network,
        "interval": interval,
    }
    for ind in ("rsi", "macd", "bbands"):
        series = await call(
            mcp,
            "getPoolIndicator",
            {
                "network": network,
                "pool_address": pool,
                "indicator": ind,
                "interval": interval,
                "limit": SETTLE,  # the newest value is settled only at the end of a long window
                "rationale": why,
            },
        )
        if not series.get("data"):
            raise ValueError(f"no {ind} data yet for this pool at {interval}")
        latest = series["data"][-1]
        values = {k: round(v, 6) for k, v in latest.items() if k != "timestamp" and is_number(v)}
        missing = [k for k in NEEDED[ind] if k not in values]
        if missing:
            raise ValueError(f"the latest {ind} has no {', '.join(missing)} yet")
        out[ind] = values
    candles = await call(
        mcp,
        "getPoolOHLCV",
        {
            "network": network,
            "pool_address": pool,
            "start": "-24h",
            "interval": interval,
            "rationale": why,
        },
    )
    if not candles or not is_number(candles[-1].get("close")):
        raise ValueError(f"no {interval} candles in the last 24 hours")
    out["price"] = round(candles[-1]["close"], 6)  # the newest candle, which may still be open
    return out


def rule(s: dict[str, Any]) -> dict[str, str]:
    """The no-model strategy. Buy needs RSI under 30 and a positive MACD histogram (oversold and
    turning up); sell needs RSI over 70 and a negative one (overbought and turning down). An
    extreme RSI alone is a hold: price can stay overbought for a long time while momentum holds up."""
    rsi, hist = s["rsi"]["value"], s["macd"]["histogram"]
    if rsi < 30:
        if hist > 0:
            return {"signal": "buy", "reason": f"RSI {rsi:.1f} is oversold and the MACD histogram turned positive."}
        return {
            "signal": "hold",
            "reason": f"RSI {rsi:.1f} is oversold, but the MACD histogram ({hist:+.4g}) has not turned up.",
        }
    if rsi > 70:
        if hist < 0:
            return {"signal": "sell", "reason": f"RSI {rsi:.1f} is overbought and the MACD histogram turned negative."}
        return {
            "signal": "hold",
            "reason": f"RSI {rsi:.1f} is overbought, but the MACD histogram ({hist:+.4g}) is still positive.",
        }
    return {"signal": "hold", "reason": f"RSI {rsi:.1f} is between 30 and 70: no extreme to act on."}


def parse_signal(text: str) -> dict[str, str] | None:
    """The model's JSON answer if it is one of the three signals, else None."""
    text = strip_thinking(text)
    try:
        d = json.loads(text[text.index("{") : text.rindex("}") + 1])  # models sometimes add prose or a code fence
    except ValueError:
        return None
    if not isinstance(d, dict) or str(d.get("signal", "")).lower() not in SIGNALS:
        return None
    return {"signal": str(d["signal"]).lower(), "reason": clean(d.get("reason") or "no reason given", 300)}


async def decide(s: dict[str, Any], llm: LLM | None) -> dict[str, str]:
    """Ask the model, and fall back to rule() when there is none or its answer is unusable."""
    if llm is None:
        return rule(s)
    # Numbers only: the pair's symbols are chosen by whoever made the token, so the model never sees them.
    facts = {k: v for k, v in s.items() if k != "pair"}
    request = {
        "model": llm.name,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": json.dumps(facts)}],
    }
    try:
        try:  # temperature 0: the same numbers should give the same signal
            reply = await llm.client.chat.completions.create(**request, temperature=0)
        except BadRequestError:  # some reasoning models accept only their default temperature
            reply = await llm.client.chat.completions.create(**request)
        answer = parse_signal(reply.choices[0].message.content or "") if reply.choices else None
        problem = "the model's answer was not one of buy, sell or hold"
    except (APIError, AttributeError, TypeError) as e:  # an API failure or a reply in an odd shape
        answer, problem = None, f"the model API failed: {type(e).__name__} {clean(e, 100)}"
    if answer:
        return answer
    fallback = rule(s)
    return {"signal": fallback["signal"], "reason": f"{fallback['reason']} (rule used: {problem})"}


async def main() -> None:
    interval = setting("SIGNAL_INTERVAL", "1h")
    pools = watchlist(os.getenv("SIGNAL_POOLS") or DEFAULT_POOLS)
    llm = model() if os.getenv("LLM_MODEL", "").strip() else None
    async with dexpaprika() as mcp:
        for network, pool in pools:
            try:
                s = await snapshot(mcp, network, pool, interval)
            except POOL_ERRORS as e:
                cause = root_cause(e)
                why = explain(cause) or (str(cause) if isinstance(cause, ValueError) else repr(cause))
                print(f"{network}:{clean(pool, 16)} skipped: {why}")
                continue
            d = await decide(s, llm)  # never raises: a failed model falls back to rule()
            print(f"{s['pair']} on {clean(network)}: {d['signal'].upper()}  {d['reason']}")
            print(
                f"  price {s['price']}  rsi {s['rsi']['value']}  macd hist {s['macd']['histogram']}  "
                f"bbands {s['bbands']['lower']} / {s['bbands']['upper']}"
            )


if __name__ == "__main__":
    run(main)
