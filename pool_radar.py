"""pool-radar: post new liquidity pools to Discord, Telegram or the terminal.

Every few minutes it asks DexPaprika for the pools created since its last pass, skips the ones
below a liquidity floor, and sends the rest with token symbols and a link. No model and no
DexPaprika key are needed. Pools reach it about an hour after they are created: the hosted MCP
server lists pools the way a free key does.

    python pool_radar.py                      # watch, with settings from .env
    python pool_radar.py --once               # one pass, then exit (for cron)
    RADAR_NETWORK=solana python pool_radar.py

The first pass only remembers the pools that already exist; alerts start with the next one.
The list of pools it has seen lives in RADAR_STATE_FILE, so for cron or CI keep that file
between runs, or every run is a first pass and posts nothing.

Settings (environment or .env):
    RADAR_NETWORK           network id, default base
    RADAR_MIN_LIQUIDITY     USD floor, default 5000
    RADAR_INTERVAL          seconds between passes, default 300
    RADAR_STATE_FILE        where seen pools are kept, default .pool_radar_seen.json
    DISCORD_WEBHOOK_URL     post to a Discord channel
    TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID   post to a Telegram chat
"""

import asyncio
import html
import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from mcp import Client

from agentkit import DexPaprikaError, call, clean, dexpaprika, root_cause, run, setting

STATE_FILE = setting("RADAR_STATE_FILE", ".pool_radar_seen.json")
PAGE_SIZE, MAX_PAGES = 100, 5  # up to 500 new pools per pass, enough for Solana every 5 minutes
WARNING = "New pools are unvetted and many are scams. Not a recommendation."


def message(network: str, pool: dict[str, Any], pair: str, quote: Callable[[str], str]) -> str:
    """The alert text. Every value that came from the chain goes through clean() and quote()."""
    address = re.sub(r"[^A-Za-z0-9_.:-]", "", str(pool.get("id", "")))
    return (
        f"New pool on {quote(network)}: {quote(pair)} on {quote(clean(pool.get('dex_name'), 40))}\n"
        f"Liquidity ${pool.get('liquidity_usd') or 0:,.0f} · 24h volume ${pool.get('volume_usd_24h') or 0:,.0f}"
        f" · {int(pool.get('transactions_24h') or 0)} txns · created {clean(pool.get('created_at'), 25)}\n"
        f"https://dexpaprika.com/{network}/pool/{address}\n{WARNING}"
    )


def send(url: str, body: dict[str, Any]) -> str:
    """POST one message. Returns "ok", "retry" (worth another pass) or "drop" (never going to work)."""
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        method="POST",
        headers={"Content-Type": "application/json", "User-Agent": "pool-radar"},
    )
    try:
        urllib.request.urlopen(req, timeout=15).close()
        return "ok"
    except urllib.error.HTTPError as e:  # the URL holds the bot token or webhook secret: never print it
        print(f"  post failed: HTTP {e.code}")
        return "retry" if e.code == 429 or e.code >= 500 else "drop"
    except OSError as e:
        print(f"  post failed: {type(e).__name__}")
        return "retry"


def post(network: str, pool: dict[str, Any], pair: str) -> bool:
    """Send one alert wherever the environment says. False means try this pool again next pass."""
    discord = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
    tg_token, tg_chat = os.getenv("TELEGRAM_BOT_TOKEN", "").strip(), os.getenv("TELEGRAM_CHAT_ID", "").strip()
    results = []
    if discord:  # code spans and no mentions: a symbol like "@everyone" stays text
        text = message(network, pool, pair, lambda s: f"`{s}`")
        results.append(send(discord, {"content": text[:2000], "allowed_mentions": {"parse": []}}))
    if tg_token and tg_chat:
        text = message(network, pool, pair, lambda s: f"<code>{html.escape(s)}</code>")
        results.append(
            send(
                f"https://api.telegram.org/bot{tg_token}/sendMessage",
                {"chat_id": tg_chat, "text": text[:4000], "parse_mode": "HTML", "disable_web_page_preview": True},
            )
        )
    if not results:
        print(message(network, pool, pair, lambda s: s) + "\n")
    # A destination that failed gets this pool again next pass, so one that worked may see it twice.
    return "retry" not in results


def load_seen() -> dict[str, None]:
    """Pool ids already handled, oldest first. A dict keeps insertion order, a set does not."""
    if not os.path.exists(STATE_FILE):
        return {}
    try:
        with open(STATE_FILE, encoding="utf-8") as f:
            return dict.fromkeys(json.load(f))
    except (OSError, ValueError, TypeError):
        print(f"{STATE_FILE} is unreadable, starting over: this pass only remembers pools.")
        return {}


def save_seen(seen: dict[str, None]) -> None:
    """Write the state atomically, so a crash mid-write never leaves a broken file."""
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(list(seen)[-5000:], f)
    os.replace(tmp, STATE_FILE)


async def new_pools(mcp: Client, network: str, seen: dict[str, None]) -> list[dict[str, Any]]:
    """Pools newer than the last one seen, newest first, following pages until a known pool."""
    pools: list[dict[str, Any]] = []
    cursor = None
    for _ in range(MAX_PAGES):
        args: dict[str, Any] = {
            "network": network,
            "sort_by": "created_at",
            "sort_dir": "desc",
            "limit": PAGE_SIZE,
            "rationale": f"Pool radar checking for new pools on {network} to alert a channel.",
        }
        if cursor:
            args["cursor"] = cursor
        page = await call(mcp, "getNetworkPools", args)
        pools += page["results"]
        if not seen or any(p["id"] in seen for p in page["results"]) or not page.get("has_next_page"):
            break  # a first pass needs one page; later passes stop at the first pool already seen
        cursor = page.get("next_cursor")
    return [p for p in pools if p["id"] not in seen]


async def scan(mcp: Client, network: str, floor: float, seen: dict[str, None]) -> int:
    """One pass: new pools filtered and posted, oldest first. Returns how many were posted."""
    first_run = not seen
    fresh = await new_pools(mcp, network, seen)
    if first_run:
        seen.update(dict.fromkeys(p["id"] for p in reversed(fresh)))
        save_seen(seen)
        print(f"First pass: remembered {len(fresh)} existing pools. Alerts start with pools created after this.")
        return 0
    posted = 0
    for pool in reversed(fresh):
        if (pool.get("liquidity_usd") or 0) >= floor:
            try:
                tokens = (
                    await call(
                        mcp,
                        "getPoolDetails",
                        {
                            "network": network,
                            "pool_address": pool["id"],
                            "rationale": "Pool radar fetching token symbols for a new pool before alerting.",
                        },
                    )
                ).get("tokens", [])
            except DexPaprikaError:  # details not ready yet: post with token addresses instead
                tokens = pool.get("tokens", [])
            pair = "/".join(clean(t.get("symbol") or str(t.get("id", "?"))[:8], 20) for t in tokens)
            if not post(network, pool, pair):
                continue  # not marked as seen, so the next pass tries it again
            posted += 1
        seen[pool["id"]] = None
        save_seen(seen)
    return posted


async def main() -> None:
    network = setting("RADAR_NETWORK", "base")
    floor = setting("RADAR_MIN_LIQUIDITY", 5000.0, float)
    interval = setting("RADAR_INTERVAL", 300, int)
    once = "--once" in sys.argv
    seen = load_seen()
    print(f"Watching {network} for new pools with at least ${floor:,.0f} liquidity.")
    failures = 0
    while True:
        try:
            async with dexpaprika() as mcp:
                posted = await scan(mcp, network, floor, seen)
            print(f"Pass done, {posted} posted, {len(seen)} pools known.")
            failures = 0
        except Exception as e:  # noqa: BLE001 - a watcher keeps going; --once reports and exits
            cause = root_cause(e)
            if once or (isinstance(cause, DexPaprikaError) and not cause.retryable):
                raise  # a wrong network id or similar: retrying will not fix it
            failures += 1
            print(f"Pass failed ({type(cause).__name__}: {cause}). Trying again next pass.")
        if once:
            return
        await asyncio.sleep(interval * min(2**failures, 8))  # back off while things keep failing


if __name__ == "__main__":
    run(main)
