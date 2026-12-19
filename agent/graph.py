import json
import os

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from agent.session import Out, _sess_path, load_session, save_session, trim
from agent.state import AgentContext, AgentState
from model.config import MAX_STEPS, SYSTEM
from model.ollama import ollama_invoke
from tools.registry import call_tool


class Chat:
    def __init__(self, model: str, tools, session: str | None):
        self.model, self.tools, self.session = model, tools, session
        self.history = load_session(session) if session else []

    def turn(self, prompt: str, out: Out, block: str = "", stub: str = "") -> str:
        messages = [{"role": "system", "content": SYSTEM.format(cwd=os.getcwd())}, *self.history,
                    {"role": "user", "content": prompt + block}]
        answer = run_agent(messages, self.tools, self.model, out)
        self.history = trim(self.history + [{"role": "user", "content": prompt + stub},
                                            {"role": "assistant", "content": answer}])
        if self.session:
            save_session(self.session, self.history)
        return answer

    def clear(self):
        self.history = []
        if self.session:
            _sess_path(self.session).unlink(missing_ok=True)

def node_model(state: AgentState, runtime: Runtime[AgentContext]) -> AgentState:
    last = state["step"] == MAX_STEPS - 1
    use_tools = runtime.context.tools if (runtime.context.tools and not last) else None
    runtime.context.out.begin()
    stream = runtime.context.out.token if runtime.context.out.mode != "quiet" else None

    if last and runtime.context.tools:
        budget_message = {"role": "user", "content": "Tool budget used up. Answer now with what you have."}
        message, calls = ollama_invoke(state["messages"]+[budget_message], 
                                       runtime.context.model, 
                                       tools=None,
                                       on_token=stream)
        return {
                "messages": state["messages"] + [budget_message, message] ,
                "tool_called": state["tool_called"],
                "step": state["step"]+1,
                "calls": [],
                }

    message, calls = ollama_invoke(state["messages"], 
                                   runtime.context.model, 
                                   runtime.context.tools,
                                   on_token=stream)

    return {
            "messages": state["messages"] + [message] ,
            "tool_called": state["tool_called"],
            "step": state["step"]+1,
            "calls": calls,
            }

def node_tool_call(state: AgentState, runtime: Runtime[AgentContext]) -> AgentState:
    messages = list()
    tool_called = state["tool_called"].copy()

    for c in state["calls"]:
        key = c.cache_key
        if key in tool_called:
            res = "ERROR: duplicate call. Use the data you already have or try a different query."
        else:
            tool_called.add(key)
            runtime.context.out.note(f"{c.name} {json.dumps(c.args, ensure_ascii=False)[:110]}")
            res = call_tool(c.name, c.args)

        messages.append({"role": "tool", "tool_name": c.name, "content": res})

    return {
            "messages": state["messages"] + messages,
            "tool_called": tool_called,
            "calls": list(),
            "step": state["step"],
            }

def route_after_model(state: AgentState) -> str:
    if state["calls"] and ( state["step"] < MAX_STEPS ):
        return "tools"
    return "end"

def run_agent(messages: list, tools, model: str, out: Out) -> str:
    state: AgentState = {
                "messages": messages.copy(),
                "tool_called": set(),
                "step": 0,
                "calls": list(),
            }

    context = AgentContext(model=model, tools=tools, out=out)
    builder = StateGraph(AgentState, context_schema=AgentContext)

    builder.add_node("model", node_model)
    builder.add_node("tool_call", node_tool_call)
    builder.add_edge(START, "model")
    builder.add_conditional_edges(
            "model", 
            route_after_model,
            {
                "tools": "tool_call",
                "end": END,
                }
            )
    builder.add_edge("tool_call", "model")

    graph = builder.compile()
    result = graph.invoke(state, context=context)

    messages = state["messages"]
    return result["messages"][-1]["content"]

