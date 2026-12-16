import json
import re
import os
import sys
import time
import urllib.request

from tools.registry import call_tool, FUNCS                                                        

try:  # pacman -S python-rich
    from rich.console import Console
    from rich.live import Live
    from rich.markdown import Markdown
    from rich.segment import Segment
    from rich.text import Text
    from rich.constrain import Constrain
    RICH = True
except ImportError:
    RICH = False

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
MODEL = os.environ.get("ASK_MODEL", "qwen3-coder:30b")
NUM_CTX = int(os.environ.get("ASK_NUM_CTX", "65536"))
MAX_STEPS = 8


MAX_WIDTH = int(os.environ.get("ASK_WIDTH", "100"))

with open("system.md", "r") as f:
    SYSTEM = f.read()

# ----------------------------------------------------------------------------- Ollama + agent loop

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


def chat(messages, tools, model, on_token=None):
    payload = {"model": model, "messages": messages, "stream": True, "keep_alive": "10m",
               "options": {"temperature": 0.1, "num_ctx": NUM_CTX}}
    if tools:
        payload["tools"] = tools
    req = urllib.request.Request(OLLAMA_URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    content, calls = [], []
    with urllib.request.urlopen(req) as r:
        for raw in r:
            if not raw.strip():
                continue
            ch = json.loads(raw)
            if ch.get("error"):
                raise RuntimeError(ch["error"])
            m = ch.get("message", {})
            if m.get("content"):
                content.append(m["content"])
                if on_token:
                    on_token(m["content"])
            calls += m.get("tool_calls") or []
    return "".join(content), calls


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
                calls.append({"function": {"name": d["name"], "arguments": d.get("arguments", {})}})
        except json.JSONDecodeError:
            pass
    return calls

def md(text: str):
    return Constrain(Markdown(text), MAX_WIDTH)

class Tail:
    """Show only the last screenful of a renderable so the live view never outgrows the terminal."""

    def __init__(self, renderable):
        self.r = renderable

    def __rich_console__(self, console, options):
        for line in console.render_lines(self.r, options, pad=False)[-max(4, console.size.height - 4):]:
            yield from line
            yield Segment.line()


class Out:
    """stream: markdown rendered live with rich (tty) | quiet: plain text printed at the end (pipes, --raw).
    Without rich installed, 'stream' degrades to plain streaming."""

    def __init__(self, mode: str):
        self.mode = "quiet" if mode == "quiet" else ("stream" if RICH else "plain")
        self.console = Console() if RICH else None
        self.live = None
        self.begin()

    def begin(self):                       # called before every model call
        self.stop()
        self._lead, self._ok, self.buf, self.streamed, self._last = "", None, "", False, 0.0

    def stop(self):                        # end the live view and print the final, complete render
        if self.live is not None:
            self.live.stop()
            self.live = None
            if self.buf.strip():
                self.console.print(md(self.buf))

    def token(self, t: str):
        if self._ok is None:               # hide text that is really a JSON/XML tool call
            self._lead += t
            s = self._lead.lstrip()
            if not s:
                return
            self._ok = not s.startswith(("{", "<"))
            t = self._lead
        if not self._ok:
            return
        self.streamed = True
        if self.mode == "plain":
            sys.stdout.write(t)
            sys.stdout.flush()
            return
        self.buf += t
        if self.live is None:
            self.live = Live(console=self.console, transient=True, refresh_per_second=12)
            self.live.start()
        if time.monotonic() - self._last > 0.08:   # throttle re-parsing; stop() renders the complete text anyway
            self.live.update(Tail(md(self.buf)))
            self._last = time.monotonic()

    def note(self, s: str):
        self.stop()
        if self.mode == "stream":
            self.console.print(Text(f"[{s}]", style="dim"))
        else:
            print(f"\033[90m[{s}]\033[0m", file=sys.stderr, flush=True)

    def emit(self, answer: str):
        self.stop()
        if self.mode == "stream":
            if not self.streamed:
                self.console.print(md(answer) if answer else Text("(no answer)", style="dim"))
            self.console.print()
        elif self.mode == "plain":
            print("" if self.streamed else answer)
        else:
            print(answer)


def run_agent(messages: list, tools, model: str, out: Out) -> str:
    seen: set = set()
    for step in range(MAX_STEPS):
        last = step == MAX_STEPS - 1
        use_tools = tools if (tools and not last) else None
        if last and tools:
            messages.append({"role": "user", "content": "Tool budget used up. Answer now with what you have."})
        out.begin()
        content, calls = chat(messages, use_tools, model, out.token if out.mode != "quiet" else None)
        native = bool(calls)
        if use_tools and not calls:
            calls = fallback_calls(content)
        if not calls:
            return content.strip()
        messages.append({"role": "assistant", "content": content if native else "", "tool_calls": calls})
        for c in calls:
            fn = c["function"]
            name, a = fn["name"], fn.get("arguments") or {}
            if isinstance(a, str):
                try:
                    a = json.loads(a)
                except json.JSONDecodeError:
                    a = {}
            key = (name, json.dumps(a, sort_keys=True))
            if key in seen:
                res = "ERROR: duplicate call. Use the data you already have or try a different query."
            else:
                seen.add(key)
                out.note(f"{name} {json.dumps(a, ensure_ascii=False)[:110]}")
                res = call_tool(name, a)
            messages.append({"role": "tool", "tool_name": name, "content": res})
    return ""

