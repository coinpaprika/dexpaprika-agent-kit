"""pool-radar: post new liquidity pools to Discord, Telegram or the terminal.

Every few minutes it asks DexPaprika for the pools created since its last pass, skips the ones
below a liquidity floor, and sends the rest with token symbols and a link. No model and no
DexPaprika key are needed. Pools reach it about an hour after they are created: the hosted MCP
server lists pools the way a free key does.

    python pool_radar.py                      # watch, with settings from .env
    python pool_radar.py --once               # one pass, then exit (for cron)
    python pool_radar.py --last 3             # also post the 3 newest existing pools now
    RADAR_NETWORK=solana python pool_radar.py

The first pass only remembers the pools that already exist; alerts start with the next one.
`--last N` posts the newest N of them straight away, which also shows the webhook works.
The list of pools it has seen lives in RADAR_STATE_FILE, so for cron or CI keep that file
between runs, or every run is a first pass.

Settings (environment or .env):
    RADAR_NETWORK           network id, default base
    RADAR_MIN_LIQUIDITY     USD floor, default 5000
    RADAR_INTERVAL          seconds between passes, default 300, at least 10
    RADAR_STATE_FILE        where seen pools are kept, default .pool_radar_seen.json
    DISCORD_WEBHOOK_URL     post to a Discord channel
    TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID   post to a Telegram chat
"""

import argparse
import asyncio
import html
import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from agentkit import DexPaprikaError, Tools, call, clean, dexpaprika, explain, root_cause, run, setting

STATE_FILE = setting("RADAR_STATE_FILE", ".pool_radar_seen.json")
PAGE_SIZE, MAX_PAGES = 100, 5  # up to 500 new pools per pass, enough for Solana every 5 minutes
MAX_BACKOFF = 900  # seconds: while the server is down, look again at least every 15 minutes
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


def send(url: str, body: dict[str, Any], where: str) -> str:
    """POST one message. Returns "ok", "retry" (worth another pass) or "drop" (this message never will).

    A destination that says the URL or token is wrong ends the run: otherwise every pool would be
    marked as handled while nothing gets posted.
    """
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
        if e.code in (401, 403, 404):
            raise SystemExit(f"{where} rejected the post (HTTP {e.code}): check the URL or token in .env.") from None
        print(f"  {where} post failed: HTTP {e.code}")
        return "retry" if e.code == 429 or e.code >= 500 else "drop"
    except OSError as e:
        print(f"  {where} post failed: {type(e).__name__}")
        return "retry"


async def post(network: str, pool: dict[str, Any], pair: str) -> bool:
    """Send one alert wherever the environment says. False means try this pool again next pass."""
    discord = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
    tg_token, tg_chat = os.getenv("TELEGRAM_BOT_TOKEN", "").strip(), os.getenv("TELEGRAM_CHAT_ID", "").strip()
    results = []
    if discord:  # code spans and no mentions: a symbol like "@everyone" stays text
        text = message(network, pool, pair, lambda s: f"`{s}`")
        body: dict[str, Any] = {"content": text[:2000], "allowed_mentions": {"parse": []}}
        results.append(await asyncio.to_thread(send, discord, body, "Discord"))
    if tg_token and tg_chat:
        text = message(network, pool, pair, lambda s: f"<code>{html.escape(s)}</code>")
        body = {
            "chat_id": tg_chat,
            "text": text[:4000],
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        url = f"https://api.telegram.org/bot{tg_token}/sendMessage"
        results.append(await asyncio.to_thread(send, url, body, "Telegram"))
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


async def new_pools(mcp: Tools, network: str, seen: dict[str, None]) -> list[dict[str, Any]]:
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
    else:
        print(
            f"More than {PAGE_SIZE * MAX_PAGES} pools were created since the last pass; older ones are "
            "skipped. Lower RADAR_INTERVAL so passes run more often."
        )
    return [p for p in pools if p["id"] not in seen]


async def pair_of(mcp: Tools, network: str, pool: dict[str, Any]) -> str:
    """The pool's token symbols, or the start of their addresses when details are not ready yet."""
    try:
        details = await call(
            mcp,
            "getPoolDetails",
            {
                "network": network,
                "pool_address": pool["id"],
                "rationale": "Pool radar fetching token symbols for a new pool before alerting.",
            },
        )
        tokens = details.get("tokens", [])
    except DexPaprikaError:
        tokens = pool.get("tokens", [])
    return "/".join(clean(t.get("symbol") or str(t.get("id", "?"))[:8], 20) for t in tokens)


async def scan(mcp: Tools, network: str, floor: float, seen: dict[str, None], last: int = 0) -> int:
    """One pass: new pools filtered and posted, oldest first. Returns how many were posted.

    On a first pass the existing pools are only remembered, except the newest `last` of them
    that pass the floor, which are posted.
    """
    first_run = not seen
    fresh = await new_pools(mcp, network, seen)
    if first_run:
        seen.update(dict.fromkeys(p["id"] for p in reversed(fresh)))
        save_seen(seen)
        print(f"First pass: remembered {len(fresh)} existing pools. Alerts start with pools created after this.")
        fresh = [p for p in fresh if (p.get("liquidity_usd") or 0) >= floor][:last]
    posted = 0
    for pool in reversed(fresh):
        if (pool.get("liquidity_usd") or 0) >= floor:
            if not await post(network, pool, await pair_of(mcp, network, pool)):
                continue  # not marked as seen, so the next pass tries it again
            posted += 1
        if pool["id"] not in seen:
            seen[pool["id"]] = None
            save_seen(seen)
    return posted


async def main() -> None:
    parser = argparse.ArgumentParser(description="Post new liquidity pools to Discord, Telegram or the terminal.")
    parser.add_argument("--once", action="store_true", help="one pass, then exit (for cron)")
    parser.add_argument("--last", type=int, default=0, metavar="N", help="on a first pass, post the N newest pools")
    opts = parser.parse_args()
    network = setting("RADAR_NETWORK", "base")
    floor = setting("RADAR_MIN_LIQUIDITY", 5000.0, float, minimum=0)
    interval = setting("RADAR_INTERVAL", 300, int, minimum=10)
    seen = load_seen()
    print(f"Watching {network} for new pools with at least ${floor:,.0f} liquidity.")
    failures = 0
    while True:
        try:
            async with dexpaprika() as mcp:
                posted = await scan(mcp, network, floor, seen, opts.last)
            print(f"Pass done, {posted} posted, {len(seen)} pools known.")
            failures = 0
        except Exception as e:  # noqa: BLE001 - a watcher keeps going; --once reports and exits
            cause = root_cause(e)
            if opts.once or (isinstance(cause, DexPaprikaError) and not cause.retryable):
                raise  # a wrong network id or similar: retrying will not fix it
            failures += 1
            print(f"Pass failed: {explain(cause) or repr(cause)}. Trying again.")
        if opts.once:
            return
        # Back off while things keep failing, but keep looking at least every MAX_BACKOFF seconds.
        await asyncio.sleep(max(interval, min(interval * 2**failures, MAX_BACKOFF)))


if __name__ == "__main__":
    run(main)
