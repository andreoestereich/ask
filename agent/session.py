import json
import re
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.constrain import Constrain
from rich.live import Live
from rich.markdown import Markdown
from rich.segment import Segment
from rich.text import Text

from model.config import CACHE, HIST_BUDGET_TOK, MAX_WIDTH, SESS_DIR, STDIN_INLINE_MAX
from tools.safety import clip


class Out:
    """stream: markdown rendered live with rich (tty) | quiet: plain text printed at the end (pipes, --raw).
    Without rich installed, 'stream' degrades to plain streaming."""

    def __init__(self, mode: str):
        self.mode = "quiet" if mode == "quiet" else "stream"
        self.console = Console()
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


# ----------------------------------------------------------------------------- sessions / chat state

def _sess_path(name: str) -> Path:
    if not re.fullmatch(r"[\w.-]+", name):
        sys.exit("session name: letters, digits, _ . - only")
    return SESS_DIR / f"{name}.json"


def load_session(name: str) -> list:
    p = _sess_path(name)
    return json.loads(p.read_text())["messages"] if p.exists() else []


def save_session(name: str, msgs: list):
    SESS_DIR.mkdir(parents=True, exist_ok=True)
    _sess_path(name).write_text(json.dumps({"updated": time.time(), "messages": msgs}, ensure_ascii=False, indent=1))


def est_tokens(msgs: list) -> int:
    return sum(len(m["content"]) // 3 + 4 for m in msgs)


def trim(msgs: list, budget: int = HIST_BUDGET_TOK) -> list:
    """Drop oldest exchanges until the memory fits its share of the context window."""
    while len(msgs) > 2 and est_tokens(msgs) > budget:
        msgs.pop(0)
        while msgs and msgs[0]["role"] != "user":
            msgs.pop(0)
    return msgs


def ingest_stdin(data: str) -> tuple[str, str]:
    """Return (block for this turn, short stub to remember). Big input goes to a file, not the prompt."""
    if len(data) <= STDIN_INLINE_MAX:
        return f"\n\n```\n{data.rstrip()}\n```", f"\n\n```\n{clip(data.rstrip(), 1500)}\n```"
    CACHE.mkdir(parents=True, exist_ok=True)
    for old in CACHE.glob("stdin-*.txt"):          # housekeeping: 7 days
        if time.time() - old.stat().st_mtime > 7 * 86400:
            old.unlink(missing_ok=True)
    p = CACHE / f"stdin-{int(time.time())}.txt"
    p.write_text(data)
    lines = data.splitlines()
    cut = lambda ls: "\n".join(l[:300] for l in ls)
    stub = f"\n\n[piped input: {len(lines)} lines saved at {p}]"
    block = (f"\n\n[Piped input is too large to inline: {len(lines)} lines, saved at {p}.\nFirst 30 lines:\n```\n"
             f"{cut(lines[:30])}\n```\nLast 30 lines:\n```\n{cut(lines[-30:])}\n```\n"
             f"Use grep_code / read_lines on that path for the rest.]")
    return block, stub

