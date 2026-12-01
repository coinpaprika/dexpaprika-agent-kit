"""Shared plumbing for the agents in this kit.

Two connections, both configured from the environment or a .env file next to this one:

- the hosted DexPaprika MCP server, which needs no install and, for most tools, no key
- any chat model behind an OpenAI-compatible API (Nebius Token Factory, OpenRouter,
  OpenAI, or a local Ollama), chosen with LLM_BASE_URL, LLM_API_KEY and LLM_MODEL

Everything a tool returns is data from the outside world. Token names and symbols are set by
whoever creates the token, so this module treats them as untrusted: chat() only runs the tools
it offered the model, and clean() strips what could do harm when such text is printed or posted.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, TypeVar
from urllib.parse import urlparse

import httpx2
from dotenv import load_dotenv
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError
from openai import APIError, AsyncOpenAI

# .env fills in whatever the real environment leaves unset. It is read here, at import, so the
# settings below see it too.
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

T = TypeVar("T")


def setting(name: str, default: T, kind: Callable[[str], T] = str) -> T:  # type: ignore[assignment]
    """One setting from the environment, or a one-line exit naming the variable if it is malformed."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return kind(raw)
    except ValueError:
        kind_name = getattr(kind, "__name__", "value")
        raise SystemExit(f"{name}={raw!r} is not a valid {kind_name}. See .env.example.") from None


MCP_URL = setting("DEXPAPRIKA_MCP_URL", "https://mcp.dexpaprika.com/streamable-http")
MCP_TIMEOUT = setting("MCP_TIMEOUT", 60.0, float)  # seconds for one tool call
MAX_TOOL_CHARS = setting("MAX_TOOL_CHARS", 6000, int)  # per tool result shown to the model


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
    ) -> None:
        self.tool, self.code, self.retryable = tool, code, retryable
        self.fallback_tool, self.suggestion = fallback_tool, suggestion
        hint = f" {suggestion}" if suggestion else ""
        super().__init__(f"{tool}: {code} {message}.{hint}".replace("..", "."))


def parse_error(tool: str, text: str) -> DexPaprikaError:
    """Turn an error result into a DexPaprikaError. DexPaprika errors are JSON; others are text."""
    try:
        err = json.loads(text)["error"]
        return DexPaprikaError(
            tool,
            str(err.get("code", "ERROR")),
            str(err.get("message", "")),
            bool(err.get("retryable")),
            err.get("fallback_tool"),
            err.get("suggestion"),
        )
    except (ValueError, KeyError, TypeError, AttributeError):
        return DexPaprikaError(tool, "TOOL_ERROR", " ".join(text.split())[:500])


# Worth another try: the network, a timeout, or an error the server marks as retryable.
TRANSIENT = (httpx2.TransportError, TimeoutError, MCPError)


@asynccontextmanager
async def dexpaprika() -> AsyncIterator[Client]:
    """An MCP session with the hosted DexPaprika server.

    Most tools work without a key. If DEXPAPRIKA_API_KEY is set, it is sent as the Authorization
    header, on its own, which unlocks the tools that need a Dev, Pro or Enterprise plan.
    """
    key = os.getenv("DEXPAPRIKA_API_KEY", "").strip()
    if not key:
        async with Client(MCP_URL, read_timeout_seconds=MCP_TIMEOUT) as client:
            yield client
        return
    if urlparse(MCP_URL).scheme != "https":
        raise SystemExit(f"Not sending DEXPAPRIKA_API_KEY to {MCP_URL}: the URL must start with https://.")
    http = httpx2.AsyncClient(headers={"Authorization": key}, timeout=httpx2.Timeout(30, read=MCP_TIMEOUT))
    async with (
        http,
        Client(streamable_http_client(MCP_URL, http_client=http), read_timeout_seconds=MCP_TIMEOUT) as client,
    ):
        yield client


async def call(mcp: Client, name: str, args: dict[str, Any], attempts: int = 3) -> Any:
    """Call one tool and return its result, parsed as JSON when it is JSON.

    Raises DexPaprikaError when the tool answers with an error. Network trouble and errors the
    server marks as retryable are tried again, up to `attempts` times with a growing pause.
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
        except (DexPaprikaError, *TRANSIENT) as e:
            if attempt == attempts or (isinstance(e, DexPaprikaError) and not e.retryable):
                raise
            await asyncio.sleep(2**attempt)


# Bidirectional overrides, control characters and backticks: what lets a token symbol rewrite a
# terminal line, break out of a quoted span or hide text.
_UNSAFE = re.compile(r"[\x00-\x1f\x7f-\x9f​-‏‪-‮⁦-⁩`]")


def clean(text: Any, limit: int = 32) -> str:
    """Untrusted text made safe to print or post: one line, no control characters, capped."""
    s = " ".join(_UNSAFE.sub(" ", str(text or "")).split())
    return (s[: limit - 1] + "…") if len(s) > limit else (s or "?")


# --- the model side ---------------------------------------------------------------------------


@dataclass
class LLM:
    client: AsyncOpenAI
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
    timeout = setting("LLM_TIMEOUT", 120.0, float)
    client = AsyncOpenAI(base_url=base, api_key=key or "local", max_retries=3, timeout=timeout)
    return LLM(client, name)


_THINK = re.compile(r"<think>.*?</think>", re.S)


def strip_thinking(text: str | None) -> str:
    """Reasoning models put their thoughts in <think> tags. Users want the answer."""
    return _THINK.sub("", text or "").strip()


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
    return out


async def run_tool(mcp: Client, name: str, arguments: str | None, allowed: set[str]) -> str:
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
        return fit(await call(mcp, name, args))
    except DexPaprikaError as e:  # the model's to fix: wrong id, missing key, bad argument
        return f"error: {e}" + (f" Fallback tool: {e.fallback_tool}." if e.fallback_tool else "")


async def chat(
    mcp: Client,
    llm: LLM,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    max_rounds: int = 8,
    on_tool: Callable[[str, str], None] | None = None,
) -> str:
    """Let the model call the offered tools until it answers in text, and return that answer.

    `messages` is extended in place, so a caller can keep the conversation going. If the rounds
    run out, the model is asked once more, with tool use turned off, to answer from what it has.
    Network errors are not handed to the model; they end the call. `on_tool(name, arguments)`
    is called before each tool runs, for showing what the agent does.
    """
    allowed = {t["function"]["name"] for t in tools}
    for rnd in range(max_rounds + 1):
        final = rnd == max_rounds
        reply = await llm.client.chat.completions.create(
            model=llm.name, messages=messages, tools=tools, tool_choice="none" if final else "auto"
        )
        msg = reply.choices[0].message
        calls = [] if final else (msg.tool_calls or [])
        # Only the standard fields go back: some providers reject extras such as reasoning.
        entry: dict[str, Any] = {"role": "assistant", "content": strip_thinking(msg.content) or None}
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
            return entry["content"] or "The model returned no answer. Try again or use a larger model."
        for tc in entry["tool_calls"]:
            if on_tool:
                on_tool(tc["function"]["name"], tc["function"]["arguments"])
            text = await run_tool(mcp, tc["function"]["name"], tc["function"]["arguments"], allowed)
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": text})
    return "No answer."  # not reached: the final round offers no tools


def forget_tool_results(messages: list[dict[str, Any]]) -> None:
    """Shrink earlier tool results once they have been answered, so a long chat fits the context."""
    for m in messages:
        if m.get("role") == "tool":
            m["content"] = "[used in an earlier answer]"


# --- running a script -------------------------------------------------------------------------


def root_cause(e: BaseException) -> BaseException:
    """The one exception inside the groups that asyncio task groups wrap errors in."""
    while isinstance(getattr(e, "exceptions", None), (list, tuple)) and len(e.exceptions) == 1:  # type: ignore[attr-defined]
        e = e.exceptions[0]  # type: ignore[attr-defined]
    return e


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
        if isinstance(cause, DexPaprikaError):
            sys.exit(str(cause))
        if isinstance(cause, TRANSIENT):
            sys.exit(f"Could not reach {MCP_URL}: {cause or type(cause).__name__}")
        if isinstance(cause, APIError):
            sys.exit(f"The model API refused the request: {cause}")
        raise
