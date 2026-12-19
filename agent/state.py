from dataclasses import dataclass
from typing import TypedDict

from agent.session import Out


class AgentState(TypedDict):
    messages: list
    tool_called: set #list of tools called in this agent loop
    step: int   #point in agent loop
    calls: list #list of pending tool calls

@dataclass
class AgentContext:
    model: str
    tools: list[dict] | None
    out: Out

