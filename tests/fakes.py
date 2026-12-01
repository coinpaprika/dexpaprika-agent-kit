"""A scripted chat model, so the tool loop can be tested without an API key.

Each step is either a list of (tool name, arguments) the model "calls", or a string it answers.
It records every request, which lets a test check what the model was sent.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

from agentkit import LLM


class ScriptedModel:
    def __init__(self, steps: list[Any], ids: bool = True) -> None:
        self.steps, self.ids = list(steps), ids
        self.requests: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **request: Any) -> Any:
        self.requests.append(request)
        step = self.steps.pop(0) if self.steps else "done"
        if isinstance(step, str):
            message = SimpleNamespace(content=step, tool_calls=None)
        else:
            message = SimpleNamespace(
                content=None,
                tool_calls=[
                    SimpleNamespace(
                        id=f"t{i}" if self.ids else None,
                        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
                    )
                    for i, (name, args) in enumerate(step)
                ],
            )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def scripted_llm(steps: list[Any], ids: bool = True) -> tuple[LLM, ScriptedModel]:
    fake = ScriptedModel(steps, ids)
    return LLM(fake, "scripted"), fake  # type: ignore[arg-type]
