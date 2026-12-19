import json
import logging
import random
import re
import string
import urllib.request
from collections.abc import Callable

from model.config import KEEP_ALIVE, NUM_CTX, OLLAMA_URL
from tools.registry import FUNCS, ToolCall

# Configure once at startup
logging.basicConfig(
    filename="app.log",
    filemode="a",  # "a" to append (default), "w" to overwrite on each run
    encoding="utf-8",
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

logger = logging.getLogger(__name__)


# 1. Match the outer <function=NAME> ... </tool_call> block
CALL_PATTERN = re.compile(
        r"<function=(?P<name>[^>]+)>\s*(?P<body>.*?)\s*</tool_call>",
        re.DOTALL)

# 2. Match each <parameter=KEY> VALUE up to the next <parameter= or end of body
PARAM_PATTERN = re.compile(
    r"<parameter=(?P<key>[^>]+)>\s*(?P<value>.*?)\s*(?:</parameter>|(?=<parameter=|</function>|</tool_call>|$))",
    re.DOTALL,
)

ALPHABET = string.ascii_lowercase + string.digits


def gen_call_id(length: int = 8) -> str:
    return "call_" + "".join(random.choices(ALPHABET, k=length))

def normalize_native_calls(raw_calls: list[dict]) -> list[ToolCall]:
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

def ollama_invoke(
        messages: list,
        model: str, 
        tools: list|None, 
        on_token: Callable[[str], None] | None = None) -> tuple:
    payload = {"model": model, 
               "messages": messages, 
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

    if on_token:
        on_token(m["content"])

    content = "".join(cot)
    if tools and not raw_calls:
        raw_calls = fallback_calls(content)
        if raw_calls:
            content = ""
    calls = normalize_native_calls(raw_calls)
    if calls:
        message = {"role": "assistant",
                   "content": content,
                   "tool_calls": [
                        c.to_ollama_dict() for c in calls
                        ]
                   }
    else:
        message = {"role": "assistant", "content": content.strip()}
    return message, calls

def fallback_calls(content: str) -> list:
    """Small models sometimes emit tool calls as JSON text instead of structured calls."""
    found = re.findall(r"<tool_(?:request|call)>\s*(\{.*?\})\s*</tool_(?:request|call)>", content, re.DOTALL)
    if not found and '"arguments"' in content:
        found = re.findall(r'(\{\s*"name"\s*:.*?"arguments"\s*:\s*\{.*?\}\s*\})', content, re.DOTALL)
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


