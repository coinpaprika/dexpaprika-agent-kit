"""Test setup: your own .env never leaks into the tests, and retries do not really sleep."""

import os

os.environ["AGENTKIT_DOTENV"] = "0"  # before agentkit is imported

import pytest  # noqa: E402

import agentkit  # noqa: E402


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr(agentkit.asyncio, "sleep", fake_sleep)
    return slept
