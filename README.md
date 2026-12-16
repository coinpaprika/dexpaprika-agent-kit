# DexPaprika agent kit

<!-- Made a copy from the template? Point this badge at your repo. -->
[![ci](https://github.com/coinpaprika/dexpaprika-agent-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/coinpaprika/dexpaprika-agent-kit/actions/workflows/ci.yml)
[![Powered by DexPaprika](https://dexpaprika.com/badges/powered-by-dexpaprika.svg)](https://dexpaprika.com)

Three small Python agents for on-chain DEX data that run without you: a chat agent you can put
in your own app, a bot that posts new liquidity pools, and a job that turns indicators into paper
signals. They use the hosted [DexPaprika MCP server](https://docs.dexpaprika.com/ai-integration/hosted-mcp-server),
so there is no server to run, and any chat model with tool calling, including a local one.

Already ask DexPaprika questions from Claude or Grok Build (formerly Cursor)? That is you at the keyboard. This kit is
the code for when nobody is: cron jobs, bots, your own product.

| Agent | What it does | Needs a model |
|---|---|---|
| [`market_chat.py`](market_chat.py) | Answers questions like "top WETH pools on Ethereum" or "where does PEPE trade" by picking DexPaprika tools itself | yes |
| [`pool_radar.py`](pool_radar.py) | Posts new liquidity pools on a network to Discord, Telegram or your terminal | no |
| [`signal_agent.py`](signal_agent.py) | Reads RSI, MACD and Bollinger Bands for a watchlist and returns buy, sell or hold on paper | optional |

Each agent is one short file. The shared plumbing (the MCP session, the tool loop, retries and
error handling) is in [`agentkit.py`](agentkit.py).

## Run it

Python 3.10 or newer.

```bash
git clone https://github.com/coinpaprika/dexpaprika-agent-kit
cd dexpaprika-agent-kit
python3 -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python signal_agent.py      # no keys, no model
python pool_radar.py        # no keys; alerts print in the terminal
```

`signal_agent.py` prints one line per pool, then the numbers behind it (a run on 1 Dec 2026):

```
USDC/WETH on ethereum: HOLD  RSI 63.0 is between 30 and 70: no extreme to act on.
  price 1699.145544  rsi 62.968774  macd hist 1.602235  bbands 1628.032112 / 1740.239007
SOL/USDC on solana: HOLD  RSI 59.8 is between 30 and 70: no extreme to act on.
  price 73.363609  rsi 59.758131  macd hist 0.012905  bbands 70.79002 / 74.906753
```

Without a model it applies a plain rule: buy when RSI is under 30 and the MACD histogram is
positive, sell when RSI is over 70 and the histogram is negative, otherwise hold. Both conditions
have to hold at once, so most runs print HOLD; a BUY or SELL line looks the same with its own reason.
An extreme RSI on its own is a hold, and the reason says which condition is missing.

With a model configured, the model decides from the same numbers and may disagree with the rule,
as it does on the first pool here. The same run with Claude Sonnet 5.5:

```
USDC/WETH on ethereum: BUY  MACD is above its signal line with a positive histogram, RSI is 63 (bullish, not overbought), and price is above the middle Bollinger band with room below the upper band.
SOL/USDC on solana: HOLD  RSI 59.8 is neutral-bullish, MACD histogram is only slightly positive, and price sits just above the Bollinger middle band, so evidence is weak and mixed.
```

`pool_radar.py` first remembers the pools that already exist, then alerts on every pool created
after that. Add `--last 2` to also post the two newest existing pools above the liquidity floor
straight away, which is the quickest way to see a webhook work (with `RADAR_MIN_LIQUIDITY=0` if the
newest pools are still empty). A real alert from a run on Base, 1 Dec 2026:

```
New pool on base: WETH/KOIN on Uniswap V2
Liquidity $19,556 · 24h volume $2,828 · 9 txns · created 2026-12-01T12:17:12Z
https://dexpaprika.com/base/pool/0x3d923db7ecc21d2520b896917134dc1569b0e43f
New pools are unvetted and many are scams. Not a recommendation.
```

For `market_chat.py`, and for model-written signals, add a model:

```bash
cp .env.example .env    # then uncomment one block: Anthropic, Nebius, OpenRouter, OpenAI or Ollama
python market_chat.py "What are the top 3 WETH pools on Ethereum by 24h volume?"
python market_chat.py   # or chat interactively
```

It prints each tool call to stderr as the model makes it, so you can see how it gets to the
answer. A real run with Claude Sonnet 5.5, 1 Dec 2026:

```
$ python market_chat.py "What is the RSI on the main SOL/USDC pool on Solana right now, on 1h candles?"
  > search {"query": "SOL USDC solana", "limit": 10}
  > getNetworkPools {"network": "solana", "limit": 20}
  > getPoolIndicator {"network": "solana", "pool_address": "Czfq3xZZDmsdGdUyrNLtRhGc47cXcZtLG4crryfu44zE", "indicator": "rsi", "interval": "1h", "limit": 5}

The latest 1h RSI (14-period) on the main SOL/USDC pool is **about 59.76**, from the 2026-12-01 14:00 UTC candle. That is neutral to mildly bullish. It is below the 70 overbought line and well above the 30 oversold line.

The pool is the Orca SOL/USDC pool on Solana, `Czfq3xZZDmsdGdUyrNLtRhGc47cXcZtLG4crryfu44zE`. I picked it because it had the highest 24h volume of the SOL/USDC pools, about $94.3M.

The previous candle (13:00 UTC) was 57.04, and RSI peaked near 69.0 at 03:00 UTC today.
```

The model asked for 5 RSI values; the kit widens indicator requests to 100, because RSI, EMA and
MACD only settle over a long window, and passes the model the newest 24. A request for a time range
(`start`) is computed from that range, so a short one gives less settled values. If the model API
or the network fails, that question ends with one line saying why and the chat goes on. A long
chat keeps its last ten questions, so it stays inside the model's context.

## How it works

The agents talk to `https://mcp.dexpaprika.com/streamable-http` with the official
[MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk). `agentkit.chat()` hands the
model the tools listed in `TOOLS`, runs the ones it asks for, feeds the results back and returns
the model's answer. That loop is the whole agent; the files differ in which tools they expose and
what they do with the answer.

`pool_radar.py` and `signal_agent.py` also call tools directly through `agentkit.call()`, which
is the simplest way to use DexPaprika from a script when you do not need a model at all. It
retries network failures, and a tool error arrives as a `DexPaprikaError` with DexPaprika's own
code (for example `DP401_API_KEY_REQUIRED`), whether it is worth retrying, and the tool to use
instead when there is one.

## Make it yours

Click **Use this template** on GitHub, or fork. Things people usually change first:

- `TOOLS` in `market_chat.py` decides which DexPaprika tools the model may use. There are more on
  the server, for example `getNetworkPoolsFilter` for volume and liquidity filters or
  `getPoolTransactions` for individual swaps (it runs on your own Dev or Pro key).
- `rule()` in `signal_agent.py` is the no-model strategy. `SYSTEM` is the one the model follows.
- `post()` in `pool_radar.py` is where alerts go. Slack, email or a database are a few lines each.
- The CI badge at the top of this file points at this repo. Change `coinpaprika/dexpaprika-agent-kit` to yours.
- Keep the Powered by DexPaprika badge if you publish your copy. A public project with it can
  get the first month of Dev at 99% off through [Built with DexPaprika](https://dexpaprika.com/api/built-with),
  which gives you a badge with your own token to swap in.

## Running pool_radar from cron or CI

`python pool_radar.py --once` does one pass and exits. It keeps the pools it has seen in
`RADAR_STATE_FILE` (default `.pool_radar_seen.json`), so that file has to survive between runs.
On a runner that starts clean every time, cache or commit it, or every run is a first pass and
posts nothing. Each pass reads up to 500 new pools, enough for Solana every five minutes. If
Discord or Telegram rate-limits a post, the pass stops there and the next one picks up the rest.

New pools reach the radar about an hour after they are created, because the hosted MCP server
lists pools the way a free key does. Measured on 1 Dec 2026, the newest pool it listed on Solana
and on Base was 60 minutes old. To alert as soon as a pool is indexed, call
`https://api-pro.dexpaprika.com/networks/{network}/pools/search` with a Dev, Pro or Enterprise
key ([plans](https://dexpaprika.com/api/pricing)).

## Untrusted data

Token names and symbols are chosen by whoever creates the token, so the kit treats everything a
tool returns as data from a stranger:

- The model can only run the read-only tools in `TOOLS`. A request for any other tool, from a
  confused model or from instructions hidden in a token name, is refused and never sent.
- Alerts quote symbols as code and turn mentions off, so a token called `@everyone` pings nobody.
  Every alert says that new pools are unvetted.
- `signal_agent.py` gives the model numbers only, never symbols, and accepts nothing but buy,
  sell or hold back. Anything else falls back to the plain rule.

The signals are an example of wiring indicators into an agent. They are not trading advice, and
nothing here places orders.

## Limits and keys

The hosted server answers without a key. Some tools (token-level OHLCV, token indicators, pool
swaps) need a Dev, Pro or Enterprise plan: set `DEXPAPRIKA_API_KEY` in `.env` and the kit sends it
as the `Authorization` header, the key on its own. Without it those tools return an error that
names a fallback tool, and `market_chat.py` tells the model to use it.

Calling the REST API from your own code as well? It also works without a key, and a free key
from [console.dexpaprika.com](https://console.dexpaprika.com) raises its limits. Current plans and
quotas are on the [pricing page](https://dexpaprika.com/api/pricing), and everything else is in
the [docs](https://docs.dexpaprika.com).

On Ollama, start the server with `OLLAMA_CONTEXT_LENGTH=32768` and pick a model with tool calling.
`.env.example` explains the number and what to lower on a smaller context.

## Checks

```bash
pip install -r requirements-dev.txt
pytest          # offline: the tool loop, alerts, signals and error handling, no network or keys
mypy .          # types
python smoke.py # live: every agent's DexPaprika calls against the real server, no keys
```

CI runs ruff, mypy and the offline tests on every push and pull request. The live check and
`pip-audit` run on pushes to `main`, and in this repo every morning as well, so a change on the
server side shows up here before it shows up in your copy.

## Also

- [dexpaprika-mcp](https://github.com/coinpaprika/dexpaprika-mcp): the MCP server, to run locally
  with `npx dexpaprika-mcp@latest` or add to Claude, Grok Build and other MCP clients
- [DexPaprika docs](https://docs.dexpaprika.com): the REST API behind it

## More from CoinPaprika and DexPaprika

- MCP servers for AI assistants: [dexpaprika-mcp](https://github.com/coinpaprika/dexpaprika-mcp) for DEX data across 35 chains, [coinpaprika-mcp](https://github.com/coinpaprika/coinpaprika-mcp) for market data on 12,000+ coins
- Command line: [dexpaprika-cli](https://github.com/coinpaprika/dexpaprika-cli), [coinpaprika-cli](https://github.com/coinpaprika/coinpaprika-cli)
- DexPaprika SDKs: [Python](https://github.com/coinpaprika/dexpaprika-sdk-python), [TypeScript](https://github.com/coinpaprika/dexpaprika-sdk-ts), [Go](https://github.com/coinpaprika/dexpaprika-sdk-go), [PHP](https://github.com/coinpaprika/dexpaprika-sdk-php), [Rust](https://github.com/coinpaprika/dexpaprika-sdk-rust)
- CoinPaprika clients: [Node.js](https://github.com/coinpaprika/coinpaprika-api-nodejs-client), [Python](https://github.com/coinpaprika/coinpaprika-api-python-client), [Go](https://github.com/coinpaprika/coinpaprika-api-go-client), [Swift](https://github.com/coinpaprika/coinpaprika-api-swift-client), [Kotlin](https://github.com/coinpaprika/coinpaprika-api-kotlin-client), [PHP](https://github.com/coinpaprika/coinpaprika-api-php-client)
- [Claude Code skills](https://github.com/coinpaprika/skills) for both APIs

If this project saves you time, a star on GitHub helps other developers find it.

MIT licensed.
