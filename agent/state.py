from typing import TypedDict

class AgentState(TypedDict):
    messages: list
    tool_called: set #list of tools called in this agent loop
    step: int   #point in agent loop
    calls: list #list of pending tool calls
