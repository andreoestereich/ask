from typing import TypedDict

class AgentState(TypedDict):
    messages: list
    tool_called: set
    step: int
    calls: list
