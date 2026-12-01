"""Shared plumbing for the agents in this kit.

Two connections, both configured from the environment or a .env file next to this one:

- the hosted DexPaprika MCP server, which needs no install and, for most tools, no key
- any chat model behind an OpenAI-compatible API (Nebius Token Factory, OpenRouter,
  OpenAI, or a local Ollama), chosen with LLM_BASE_URL, LLM_API_KEY and LLM_MODEL

Everything a tool returns is data from the outside world. Token names and symbols are set by
whoever creates the token, so this module treats them as untrusted: chat() only runs the tools
it offered the model, and clean() and printable() strip what could do harm when such text is
printed or posted.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import sys
import unicodedata
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar
from urllib.parse import urlparse

import httpx2
from dotenv import load_dotenv
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError
from mcp_types import INTERNAL_ERROR, REQUEST_TIMEOUT
from openai import APIError, AsyncOpenAI

# .env fills in whatever the real environment leaves unset. It is read here, at import, so the
# settings below see it too. The tests set AGENTKIT_DOTENV=0 so your own .env cannot change them.
if os.getenv("AGENTKIT_DOTENV", "1") != "0":
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

T = TypeVar("T")


def setting(name: str, default: T, kind: Callable[[str], T] = str, minimum: float | None = None) -> T:  # type: ignore[assignment]
    """One setting from the environment, or a one-line exit naming the variable if it is malformed."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = kind(raw)
    except ValueError:
        kind_name = getattr(kind, "__name__", "value")
        raise SystemExit(f"{name}={raw!r} is not a valid {kind_name}. See .env.example.") from None
    if minimum is not None and value < minimum:  # type: ignore[operator]
        raise SystemExit(f"{name}={raw!r} is too small: use {minimum:g} or more.")
    return value


MCP_URL = setting("DEXPAPRIKA_MCP_URL", "https://mcp.dexpaprika.com/streamable-http")
MCP_TIMEOUT = setting("MCP_TIMEOUT", 60.0, float, minimum=1)  # seconds for one tool call
MAX_TOOL_CHARS = setting("MAX_TOOL_CHARS", 6000, int, minimum=500)  # per tool result shown to the model
TURN_TOOL_CHARS = setting("TURN_TOOL_CHARS", 24000, int, minimum=2000)  # all tool results in one answer
MAX_CALLS_PER_REPLY = 4  # tool calls run from one model reply; the rest are refused


class DexPaprikaError(RuntimeError):
    """A tool answered with an error. `code` is DexPaprika's own, such as DP401_API_KEY_REQUIRED."""

    def __init__(
        self,
        tool: str,
        code: str,
        message: str,
        retryable: bool = False,
        fallback_tool: str | None = None,
        suggestion: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        self.tool, self.code, self.retryable = tool, code, retryable
        self.fallback_tool, self.suggestion, self.retry_after = fallback_tool, suggestion, retry_after
        hint = f" {suggestion}" if suggestion else ""
        super().__init__(f"{tool}: {code} {message}.{hint}".replace("..", "."))


def parse_error(tool: str, text: str) -> DexPaprikaError:
    """Turn an error result into a DexPaprikaError. DexPaprika errors are JSON; others are text."""
    try:
        err = json.loads(text)["error"]
        try:  # sent with DP429_RATE_LIMITED when the API says how long to wait
            retry_after = float(err["retry_after_seconds"])
        except (KeyError, TypeError, ValueError):
            retry_after = None
        return DexPaprikaError(
            tool,
            str(err.get("code", "ERROR")),
            str(err.get("message", "")),
            bool(err.get("retryable")),
            err.get("fallback_tool"),
            err.get("suggestion"),
            retry_after,
        )
    except (ValueError, KeyError, TypeError, AttributeError):
        return DexPaprikaError(tool, "TOOL_ERROR", " ".join(text.split())[:500])


class Tools(Protocol):
    """What call() needs from a session: one method. mcp.Client has it, and so does a test fake."""

    async def call_tool(self, name: str, arguments: dict[str, Any], /) -> Any: ...


# The network itself failing. A caller that wants to survive an outage catches these.
NETWORK_ERRORS = (httpx2.TransportError, TimeoutError, ConnectionError, MCPError)


# What the MCP SDK raises for an HTTP error status other than 404 that has no JSON-RPC body, such
# as a 502 from a proxy. The SDK drops the status code, so this message is all there is to go on.
HTTP_ERROR = "Server returned an error response"


def is_http_error(e: BaseException) -> bool:
    return isinstance(e, MCPError) and e.code == INTERNAL_ERROR and e.message == HTTP_ERROR


def is_transient(e: BaseException) -> bool:
    """Worth another try: a network failure, a timeout, an HTTP error status, or an error marked retryable."""
    if isinstance(e, DexPaprikaError):
        return e.retryable
    if isinstance(e, MCPError):  # a closed session or a protocol error will not fix itself
        return e.code == REQUEST_TIMEOUT or is_http_error(e)
    return isinstance(e, (httpx2.TransportError, TimeoutError, ConnectionError))


def backoff(attempt: int, hint: float | None = None) -> float:
    """Seconds to wait before another try: 2, 4, 8... plus up to a second of jitter, or longer if
    the server asked for it (capped at a minute)."""
    return max(2**attempt + random.random(), min(hint or 0, 60))


def mcp_headers() -> dict[str, str]:
    """The Authorization header when DEXPAPRIKA_API_KEY is set: the key on its own, only over https."""
    key = os.getenv("DEXPAPRIKA_API_KEY", "").strip()
    if not key:
        return {}
    if urlparse(MCP_URL).scheme != "https":
        raise SystemExit(f"Not sending DEXPAPRIKA_API_KEY to {MCP_URL}: the URL must start with https://.")
    return {"Authorization": key}


@asynccontextmanager
async def _keyed_client(headers: dict[str, str]) -> AsyncIterator[Client]:
    http = httpx2.AsyncClient(headers=headers, timeout=httpx2.Timeout(30, read=MCP_TIMEOUT))
    async with (
        http,
        Client(streamable_http_client(MCP_URL, http_client=http), read_timeout_seconds=MCP_TIMEOUT) as client,
    ):
        yield client


@asynccontextmanager
async def dexpaprika(attempts: int = 3) -> AsyncIterator[Client]:
    """An MCP session with the hosted DexPaprika server, retried if connecting fails.

    Most tools work without a key. If DEXPAPRIKA_API_KEY is set, it is sent as the Authorization
    header, on its own, which unlocks the tools that need a Dev, Pro or Enterprise plan.
    """
    headers = mcp_headers()
    for attempt in range(1, attempts + 1):
        stack = AsyncExitStack()
        session: AbstractAsyncContextManager[Client] = (
            _keyed_client(headers) if headers else Client(MCP_URL, read_timeout_seconds=MCP_TIMEOUT)
        )
        try:
            client = await stack.enter_async_context(session)
        except Exception as e:
            await stack.aclose()
            if attempt == attempts or not is_transient(root_cause(e)):
                raise
            await asyncio.sleep(backoff(attempt))
            continue
        async with stack:
            yield client
        return


async def call(mcp: Tools, name: str, args: dict[str, Any], attempts: int = 3) -> Any:
    """Call one tool and return its result, parsed as JSON when it is JSON.

    Raises DexPaprikaError when the tool answers with an error. Network failures, timeouts and
    errors the server marks as retryable are tried again, up to `attempts` times with a growing pause.
    Every DexPaprika read tool takes a short `rationale`; one is filled in if the caller has none.
    """
    args = {"rationale": f"DexPaprika agent kit calling {name} for its scheduled task.", **args}
    for attempt in range(1, attempts + 1):
        try:
            result = await mcp.call_tool(name, args)
            text = "".join(getattr(c, "text", "") for c in result.content)
            if result.is_error:
                raise parse_error(name, text)
            try:
                return json.loads(text)
            except ValueError:
                return text
        except (DexPaprikaError, *NETWORK_ERRORS) as e:
            if attempt == attempts or not is_transient(e):
                raise
            await asyncio.sleep(backoff(attempt, getattr(e, "retry_after", None)))


# Control, format (bidi overrides, zero-width, Unicode tags, soft hyphen), surrogate, private-use,
# unassigned and line/paragraph separator characters: what lets text rewrite a terminal line,
# hide words or smuggle instructions. Backticks too, so a symbol cannot leave a quoted span.
_UNSAFE_CATEGORIES = {"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"}


def _unsafe(ch: str) -> bool:
    return ch == "`" or unicodedata.category(ch) in _UNSAFE_CATEGORIES


def clean(text: Any, limit: int = 32) -> str:
    """Untrusted text made safe to print or post: one line, no hidden or control characters, capped."""
    s = " ".join("".join(" " if _unsafe(ch) else ch for ch in str(text or "")).split())
    return (s[: limit - 1] + "…") if len(s) > limit else (s or "?")


def printable(text: Any) -> str:
    """Longer text, such as a model's answer, safe for a terminal: line breaks kept, nothing else hidden."""
    return "".join(ch if ch in "\n\t" or not _unsafe(ch) or ch == "`" else "" for ch in str(text or ""))


# --- the model side ---------------------------------------------------------------------------


@dataclass
class LLM:
    client: Any  # an AsyncOpenAI client, or anything with the same chat.completions.create
    name: str


def model() -> LLM:
    """The chat model from LLM_BASE_URL, LLM_API_KEY and LLM_MODEL, or a one-line exit saying what is missing."""
    name = os.getenv("LLM_MODEL", "").strip()
    if not name:
        raise SystemExit("No model configured. Uncomment one block in .env (copy it from .env.example).")
    base = os.getenv("LLM_BASE_URL", "").strip() or None
    key = os.getenv("LLM_API_KEY", "").strip()
    local = urlparse(base or "").hostname in {"localhost", "127.0.0.1", "::1", "host.docker.internal"}
    if not key and not local:
        raise SystemExit(
            f"LLM_API_KEY is empty for {base or 'api.openai.com'}. Only a local server such as Ollama runs without one."
        )
    timeout = setting("LLM_TIMEOUT", 120.0, float, minimum=1)
    client = AsyncOpenAI(base_url=base, api_key=key or "local", max_retries=3, timeout=timeout)
    return LLM(client, name)


_THINK = re.compile(r"<think>.*?</think>", re.S)
# Tool calls written into the text instead of the tool-calling interface (common in small models).
_TEXT_TOOL_CALL = re.compile(r"<tool_call>|<\|tool_call|\[TOOL_CALLS\]|<function=")


def strip_thinking(text: str | None) -> str:
    """Reasoning models put their thoughts in <think> tags, sometimes unclosed. Users want the answer."""
    text = _THINK.sub("", text or "")
    if "</think>" in text:  # the opening tag was in the prompt template
        text = text.rsplit("</think>", 1)[1]
    if "<think>" in text:  # cut off before it closed
        text = text.split("<think>", 1)[0]
    return text.strip()


def fit(data: Any) -> str:
    """A tool result as compact JSON, cut to MAX_TOOL_CHARS with a note the model can act on."""
    text = data if isinstance(data, str) else json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    if len(text) <= MAX_TOOL_CHARS:
        return text
    return (
        text[:MAX_TOOL_CHARS] + f"\n[truncated: showing {MAX_TOOL_CHARS} of {len(text)} characters. "
        "If you need the rest, call the tool again with a smaller limit.]"
    )


async def openai_tools(mcp: Client, only: list[str]) -> list[dict[str, Any]]:
    """The named server tools, in the shape chat completions expects."""
    tools = (await mcp.list_tools()).tools
    out = []
    for t in tools:
        if t.name in only:
            schema = {k: v for k, v in t.input_schema.items() if k != "$schema"}
            function = {"name": t.name, "description": t.description or "", "parameters": schema}
            out.append({"type": "function", "function": function})
    missing = sorted(set(only) - {t.name for t in tools})
    if missing:  # renamed or retired on the server: say so rather than quietly offer fewer tools
        print(f"Not on the server, so not offered to the model: {', '.join(missing)}", file=sys.stderr)
    return out


# Indicator series come oldest first, and RSI, EMA and MACD only settle over a long window: on
# 1 Dec 2026 a 2-value window gave a MACD histogram of the wrong sign. So the chat always asks for
# at least SETTLE values and shows the model the newest SHOW of them.
SERIES_TOOLS = ("getPoolIndicator", "getTokenIndicator")
SETTLE, SHOW, MOST = 100, 24, 1000  # MOST is the server's own maximum


def settle(name: str, args: dict[str, Any]) -> None:
    """Widen a short indicator request to SETTLE values, capped at MOST. A request for a time range
    gets MOST, so the whole range comes back and its last values really are the newest."""
    if name not in SERIES_TOOLS:
        return
    if args.get("start") is not None:
        args["limit"] = MOST
        return
    try:
        asked = int(args.get("limit") or 0)
    except (TypeError, ValueError, OverflowError):  # OverflowError: a limit of 1e999
        asked = 0
    args["limit"] = min(max(asked, SETTLE), MOST)


def newest(name: str, data: Any) -> Any:
    """Keep only the newest SHOW values of an indicator series, which is what an answer needs."""
    series = data.get("data") if isinstance(data, dict) else None
    if name not in SERIES_TOOLS or not isinstance(series, list) or len(series) <= SHOW:
        return data
    rest = {k: v for k, v in data.items() if k not in ("has_next_page", "next_cursor")}
    if data.get("has_next_page"):  # the range held more than one request returns: these stop short of now
        note = (
            f"the last {SHOW} of the first {len(series)} values of a longer range, oldest first, so not the "
            "newest. For newer values use a later start or a longer interval."
        )
    else:
        note = f"the newest {SHOW} of {len(series)} values, oldest first"
    return {**rest, "data": series[-SHOW:], "note": note}


async def run_tool(mcp: Tools, name: str, arguments: str | None, allowed: set[str]) -> str:
    """Run one tool call from the model and return what the model should read next."""
    if name not in allowed:  # the model can only use what it was offered, whatever it read
        return f"error: {name} is not available. Use one of: {', '.join(sorted(allowed))}."
    try:
        args = json.loads(arguments or "{}")
    except ValueError:
        return "error: the arguments were not valid JSON. Send a JSON object."
    if not isinstance(args, dict):
        return "error: the arguments must be a JSON object."
    args.setdefault("rationale", f"Agent kit chat: the model called {name} to answer a user question.")
    try:
        settle(name, args)
        return fit(newest(name, await call(mcp, name, args)))
    except DexPaprikaError as e:  # the model's to fix: wrong id, missing key, bad argument
        return f"error: {e}" + (f" Fallback tool: {e.fallback_tool}." if e.fallback_tool else "")


NUDGE = (
    "That reply wrote a tool call as text, which runs nothing. "
    "Call the tool through tool calling, or answer in plain text."
)
_CLOSING_TAG = re.compile(r"<\s*/\s*tool_result", re.IGNORECASE)


def as_data(text: str) -> str:
    """A tool result marked as data for the model. A closing tag inside it, in any case or spacing,
    cannot end the block early."""
    # "<\/tool-result" reads the same to a person and matches no closing tag, in any spelling.
    return "<tool_result>\n" + _CLOSING_TAG.sub("<\\/tool-result", text) + "\n</tool_result>"


DROPPED = "[earlier result dropped to fit the context. Call the tool again if you still need it.]"


def _keep_within_budget(turn: list[dict[str, Any]]) -> None:
    """Drop the oldest tool results of this answer once together they pass TURN_TOOL_CHARS."""
    results = [m for m in turn if m.get("role") == "tool"]
    total = sum(len(m["content"]) for m in results)
    last_reply = max((i for i, m in enumerate(turn) if m.get("role") == "assistant"), default=-1)
    older = [m for m in turn[: max(last_reply, 0)] if m.get("role") == "tool"]
    for m in older:  # the newest round's results are always kept
        if total <= TURN_TOOL_CHARS:
            return
        total -= len(m["content"]) - len(DROPPED)
        m["content"] = DROPPED


async def chat(
    mcp: Tools,
    llm: LLM,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    max_rounds: int = 8,
    on_tool: Callable[[str, str], None] | None = None,
) -> str:
    """Let the model call the offered tools until it answers in text, and return that answer.

    `messages` is extended in place, so a caller can keep the conversation going. If the rounds
    run out, the model is asked once more, with tool use turned off, to answer from what it has.
    Tool results in one answer are kept under TURN_TOOL_CHARS by dropping the oldest. If the model
    or the network fails, `messages` is put back as it was and the error is raised, so the
    conversation stays valid for another question. `on_tool(name, arguments)` is called before
    each tool runs, for showing what the agent does.
    """
    allowed = {t["function"]["name"] for t in tools}
    start = len(messages)
    try:
        for rnd in range(max_rounds + 1):
            final = rnd == max_rounds
            _keep_within_budget(messages[start:])
            reply = await llm.client.chat.completions.create(
                model=llm.name, messages=messages, tools=tools, tool_choice="none" if final else "auto"
            )
            msg = reply.choices[0].message if reply.choices else None
            # Only function calls: a proxy or newer SDK may send other kinds, which this loop cannot run.
            calls = [] if final or msg is None else [tc for tc in msg.tool_calls or [] if getattr(tc, "function", None)]
            # Only the standard fields go back: some providers reject extras such as reasoning.
            entry: dict[str, Any] = {"role": "assistant", "content": strip_thinking(msg and msg.content) or None}
            if calls:
                entry["tool_calls"] = [
                    {
                        "id": tc.id or f"call_{rnd}_{i}",
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"},
                    }
                    for i, tc in enumerate(calls)
                ]
            messages.append(entry)
            if not calls:
                answer = entry["content"] or ""
                if not answer:  # an assistant entry with neither text nor tool calls is rejected later
                    messages.pop()
                    return "The model gave no usable answer. Try again, or use a model with tool-calling support."
                if _TEXT_TOOL_CALL.search(answer) and not final:
                    messages.append(
                        {
                            "role": "user",
                            "content": NUDGE,
                        }
                    )
                    continue
                if _TEXT_TOOL_CALL.search(answer):
                    return "The model gave no usable answer. Try again, or use a model with tool-calling support."
                return answer
            for i, tc in enumerate(entry["tool_calls"]):
                name, arguments = tc["function"]["name"], tc["function"]["arguments"]
                if i >= MAX_CALLS_PER_REPLY:
                    text = f"error: only {MAX_CALLS_PER_REPLY} tool calls run per reply. Send this one again."
                else:
                    if on_tool:
                        on_tool(name, arguments)
                    text = await run_tool(mcp, name, arguments, allowed)
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": as_data(text)})
    except BaseException:
        del messages[start:]  # no half-finished tool calls left behind
        raise
    return "No answer."  # not reached: the final round offers no tools


def forget_tool_results(messages: list[dict[str, Any]], keep_turns: int = 10) -> None:
    """Shrink a long chat to fit the context: answered tool results become a stub, and only the
    last `keep_turns` questions are kept, whole, after any leading system message."""
    for m in messages:
        if m.get("role") == "tool":
            m["content"] = "[used in an earlier answer]"
    first = 1 if messages and messages[0].get("role") == "system" else 0
    questions = [
        i for i, m in enumerate(messages) if i >= first and m.get("role") == "user" and m.get("content") != NUDGE
    ]
    if len(questions) > keep_turns:  # cut at a question, so no tool reply loses its call
        del messages[first : questions[-keep_turns]]


# --- running a script -------------------------------------------------------------------------


def root_cause(e: BaseException) -> BaseException:
    """The one exception inside the groups that asyncio task groups wrap errors in."""
    while isinstance(getattr(e, "exceptions", None), (list, tuple)) and len(e.exceptions) == 1:  # type: ignore[attr-defined]
        e = e.exceptions[0]  # type: ignore[attr-defined]
    return e


def explain(e: BaseException) -> str | None:
    """One readable line for the failures people actually hit, or None for a real bug."""
    cause = root_cause(e)
    if isinstance(cause, DexPaprikaError):
        return str(cause)
    if is_http_error(cause):
        return (
            f"{MCP_URL} answered with an HTTP error (the MCP SDK does not say which). "
            "Check DEXPAPRIKA_MCP_URL and DEXPAPRIKA_API_KEY, or try again later."
        )
    if isinstance(cause, MCPError) and not is_transient(cause):
        return f"The DexPaprika MCP server returned an error: {cause}"
    if isinstance(cause, NETWORK_ERRORS):
        return f"Could not reach {MCP_URL}: {cause or type(cause).__name__}"
    if isinstance(cause, APIError):
        return f"The model API refused the request: {cause}"
    return None


def run(main: Callable[[], Awaitable[None]]) -> None:
    """Run an agent and turn the usual failures into one readable line instead of a traceback."""
    try:
        asyncio.run(main())  # type: ignore[arg-type]
    except KeyboardInterrupt:
        print()
    except BaseException as e:  # noqa: BLE001 - re-raised below when it is not one we explain
        cause = root_cause(e)
        if isinstance(cause, SystemExit):
            sys.exit(cause.code)
        line = explain(cause)
        if line is None:
            raise
        sys.exit(printable(line))
