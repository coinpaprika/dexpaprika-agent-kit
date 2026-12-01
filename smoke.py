"""Run every agent's DexPaprika calls against the live server, with a scripted model in place of a real one.

CI runs this every day so a change on the server side shows up here before it shows up in
someone's copy. Exits non-zero if anything no longer works. Needs no keys.

    python smoke.py
"""

import os
import sys

import market_chat
import pool_radar
import signal_agent
from agentkit import DexPaprikaError, call, chat, dexpaprika, openai_tools, run
from tests.fakes import scripted_llm

failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("ok    " if ok else "FAIL  ") + what)
    if not ok:
        failures.append(what)


async def main() -> None:
    for name in ("DISCORD_WEBHOOK_URL", "TELEGRAM_BOT_TOKEN", "DEXPAPRIKA_API_KEY"):
        os.environ.pop(name, None)  # no posting and no key: this checks what everyone gets

    async with dexpaprika() as mcp:
        tools = await openai_tools(mcp, only=market_chat.TOOLS)
        missing = sorted(set(market_chat.TOOLS) - {t["function"]["name"] for t in tools})
        check(not missing, f"market-chat tools all on the server {missing or ''}")

        # The tool loop end to end against the live server, with a scripted model.
        llm, _ = scripted_llm([[("search", {"query": "pepe"})], [("submitFeedback", {})], "done"])
        messages = [{"role": "system", "content": market_chat.SYSTEM}, {"role": "user", "content": "find pepe"}]
        await chat(mcp, llm, messages, tools)
        found = messages[3]["content"]
        check(
            found.startswith("<tool_result>\n{") and "pepe" in found.lower(),
            "market-chat loop: search ran, result reached the model",
        )
        check("not available" in messages[5]["content"], "market-chat loop: a tool it was not offered is refused")

        fresh = await pool_radar.new_pools(mcp, "solana", {})
        check(len(fresh) > 0 and all("id" in p for p in fresh), f"pool-radar sees {len(fresh)} recent pools on solana")

        for network, pool in signal_agent.watchlist(signal_agent.DEFAULT_POOLS):
            s = await signal_agent.snapshot(mcp, network, pool, "1h")
            d = signal_agent.rule(s)
            check(
                0 <= s["rsi"]["value"] <= 100 and s["price"] > 0 and d["signal"] in signal_agent.SIGNALS,
                f"signal-agent {s['pair']} on {network}: rsi {s['rsi']['value']:.1f}, {d['signal']}",
            )

        try:  # a keyless call to a plan tool must come back as a typed error with a fallback
            await call(
                mcp,
                "getTokenOHLCV",
                {"network": "solana", "start": "-1d", "token_address": "So11111111111111111111111111111111111111112"},
            )
            check(False, "keyless getTokenOHLCV returned data, expected DP401")
        except DexPaprikaError as e:
            check(e.code == "DP401_API_KEY_REQUIRED" and bool(e.fallback_tool), f"errors arrive typed: {e.code}")


if __name__ == "__main__":
    run(main)
    sys.exit(1 if failures else 0)
