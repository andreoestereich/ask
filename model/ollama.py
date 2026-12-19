import json
import re
import os
import sys
import time


import random
import string


import urllib.request
from dataclasses import dataclass
from collections import OrderedDict
from typing import Any, Literal, Callable, List, Tuple

from tools.registry import call_tool, FUNCS                                                        
from agent.session import load_session, trim, save_session, _sess_path, Out, md, Tail
from model.config import NUM_CTX, SYSTEM, OLLAMA_URL, MAX_WIDTH, MAX_STEPS, KEEP_ALIVE
from agent.state import AgentState

import logging

# Configure once at startup
logging.basicConfig(
    filename="app.log",
    filemode="a",          # "a" to append (default), "w" to overwrite on each run
    encoding="utf-8",
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

logger = logging.getLogger(__name__)


# 1. Match the outer <function=NAME> ... </tool_call> block
CALL_PATTERN = re.compile(r"<function=(?P<name>[^>]+)>\s*(?P<body>.*?)\s*</tool_call>", re.DOTALL)

# 2. Match each <parameter=KEY> VALUE up to the next <parameter= or end of body
PARAM_PATTERN = re.compile(
    r"<parameter=(?P<key>[^>]+)>\s*(?P<value>.*?)\s*(?:</parameter>|(?=<parameter=|</function>|</tool_call>|$))",
    re.DOTALL,
)

ALPHABET = string.ascii_lowercase + string.digits



# ----------------------------------------------------------------------------- Ollama + agent loop

@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]
    # source: Literal["native", "xml", "json"]

    @property
    def cache_key(self) -> str:
        """Canonical key ignoring random ID and source for ToolCallCache."""
        return f"{self.name}:{json.dumps(self.args, sort_keys=True, separators=(',', ':'))}"

    def to_ollama_dict(self) -> dict[str, Any]:
        """Serialize back into assistant message tool_calls format."""
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.args,
            },
        }

    def to_openai_dict(self) -> dict[str, Any]:
        """Serialize back into assistant message tool_calls format."""
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.args),
            },
        }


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


def gen_call_id(length: int = 8) -> str:
    return "call_" + "".join(random.choices(ALPHABET, k=length))

def normalize_native_calls(raw_calls: List[dict]) -> List[ToolCall]:
    norm_calls = list()
    for raw in raw_calls:
        if not isinstance(raw, dict):
            continue

        function = raw.get("function")
        if not isinstance(function, dict):
            continue

        norm_calls.append(
                ToolCall(
                    id=gen_call_id(),
                    name=function["name"],
                    args=function["arguments"],
                    )
                )
    return norm_calls

def invoke(state: AgentState, tools, model, on_token=None) -> AgentState:
    payload = {"model": model, 
               "messages": state["messages"], 
               "stream": True, "keep_alive": KEEP_ALIVE,
               "options": {"temperature": 0.1, "num_ctx": NUM_CTX}}
    if tools:
        payload["tools"] = tools
    req = urllib.request.Request(OLLAMA_URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    cot, raw_calls = list(), list()
    with urllib.request.urlopen(req) as r:
        for raw in r:
            if not raw.strip():
                continue
            ch = json.loads(raw)
            if ch.get("error"):
                raise RuntimeError(ch["error"])
            m = ch.get("message", {})
            if m.get("content"):
                cot.append(m["content"])
                if on_token:
                    on_token(m["content"])
            raw_calls += m.get("tool_calls") or []

    content = "".join(cot)
    if tools and not raw_calls:
        raw_calls = fallback_calls(content)
        if raw_calls:
            content = ""
    calls = normalize_native_calls(raw_calls)
    if calls:
        message = {"role": "assistant",
                   "content": state["messages"][-1]["content"],
                   "tool_calls": [
                        c.to_ollama_dict() for c in state["calls"]
                        ]
                   }
    else:
        message = {"role": "assistant", "content": content.strip()}
    return {
            "messages": state["messages"] + [message] ,
            "tool_called": state["tool_called"],
            "step": state["step"],
            "calls": calls,
            }

def fallback_calls(content: str) -> list:
    """Small models sometimes emit tool calls as JSON text instead of structured calls."""
    found = re.findall(r"<tool_(?:request|call)>\s*(\{.*?\})\s*</tool_(?:request|call)>", content, re.S)
    if not found and '"arguments"' in content:
        found = re.findall(r'(\{\s*"name"\s*:.*?"arguments"\s*:\s*\{.*?\}\s*\})', content, re.S)
    calls = []
    for raw in found:
        try:
            d = json.loads(raw)
            if d.get("name") in FUNCS:
                calls.append({"id": gen_call_id(), "function": {"name": d["name"], "arguments": d.get("arguments", {})}})
        except json.JSONDecodeError:
            pass
    if not calls:
        for call_match in CALL_PATTERN.finditer(content):
            func_name = call_match.group("name").strip()
            body = call_match.group("body")
            params = {
                    p.group("key").strip(): p.group("value").strip()
                    for p in PARAM_PATTERN.finditer(body)
                    }
            calls.append({"id": gen_call_id(), "function": {"name": func_name, "arguments": params}})
    return calls

def node_tool_call(state: AgentState, out: Out) -> AgentState:
    messages = list()
    tool_called = state["tool_called"].copy()

    for c in state["calls"]:
        key = c.cache_key
        if key in state["tool_called"]:
            res = "ERROR: duplicate call. Use the data you already have or try a different query."
        else:
            tool_called.add(key)
            out.note(f"{c.name} {json.dumps(c.args, ensure_ascii=False)[:110]}")
            res = call_tool(c.name, c.args)

        messages.append({"role": "tool", "tool_name": c.name, "content": res})

    return {
            "messages": state["messages"] + messages,
            "tool_called": tool_called,
            "calls": list(),
            "step": state["step"],
            }

def run_agent(messages: list, tools, model: str, out: Out) -> str:
    state: AgentState = {
                "messages": messages.copy(),
                "tool_called": set(),
                "step": 0,
                "calls": list(),
            }

    for _ in range(MAX_STEPS):
        state["step"] += 1
        last = state["step"] == MAX_STEPS - 1
        use_tools = tools if (tools and not last) else None
        if last and tools:
            message = {"role": "user", "content": "Tool budget used up. Answer now with what you have."}
            messages.append(message)
            state["messages"].append(message)
        out.begin()
        state = invoke(state, use_tools, model, out.token if out.mode != "quiet" else None)
        if not state["calls"]:
            return state["messages"][-1]["content"]

        messages.append(state["messages"][-1])

        state = node_tool_call(state, out)
    return ""

