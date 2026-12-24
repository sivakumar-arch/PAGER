"""Agent runtimes: what happens when the gate dispatches a hop to an agent.

The gate decides who may receive the data; the runtime produces the agent's output, which
becomes the next hop's input unless the plan fixes that input.
"""

from __future__ import annotations

from typing import Callable, Protocol

from src.models.agent import Agent


class AgentRuntime(Protocol):
    def run(self, hop: int, capability: str, agent: Agent, text: str) -> str: ...


class MockRuntime:
    """Returns fixed outputs per hop; a declassifier capability is run by `deidentify`.

    Used to replay the frozen gate scenarios, whose step outputs are recorded mocks.
    """

    def __init__(self, outputs: dict[int, str | None], deidentify: Callable[[str], str],
                 declassifiers: frozenset[str] = frozenset({"text.deidentify"})):
        self._outputs, self._deidentify, self._declass = outputs, deidentify, declassifiers
        self.calls: list[tuple[int, str, str]] = []      # (hop, capability, agent id)

    def run(self, hop: int, capability: str, agent: Agent, text: str) -> str:
        self.calls.append((hop, capability, agent.id))
        if capability in self._declass:
            return self._deidentify(text)
        return self._outputs.get(hop) or ""
