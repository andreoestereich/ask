#!/usr/bin/env python3
"""ask - local-LLM helper (Ollama): REPL, sessions, tree-sitter + LSP
code navigation, read-only system tools.

  ask
  ask -s wifi
  ask "why is my wifi dropping?"
  journalctl -b -p err | ask -i -s wifi "anything stand out?"
  ask --doctor

Language servers are whatever you already have for nvim;
override in ~/.config/ask/lsp.json.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import urllib.error

from agent.session import _sess_path, ingest_stdin, Out
from agent.graph import Chat
from tools.registry import TOOLS

from cli import doctor, repl
from model.config import (
    MODEL,
    NUM_CTX,
    OLLAMA_URL,
    SESS_DIR,
    STATE,
)

def main():
    ap = argparse.ArgumentParser(prog="ask", description="Local LLM helper: REPL, sessions, code navigation, read-only system tools.")
    ap.add_argument("prompt", nargs="*")
    ap.add_argument("-s", "--session", help="named session with persistent memory")
    ap.add_argument("-i", "--interactive", action="store_true", help="stay in a readline REPL after the first prompt")
    ap.add_argument("-m", "--model", default=MODEL)
    ap.add_argument("--no-tools", action="store_true", help="plain chat, no tool calling")
    ap.add_argument("--raw", action="store_true", help="plain text output (no markdown rendering / live view)")
    ap.add_argument("--forget", action="store_true", help="wipe the named session first")
    ap.add_argument("--sessions", action="store_true", help="list sessions")
    ap.add_argument("--doctor", action="store_true", help="show detected parsers, language servers and helpers")
    a = ap.parse_args()

    if a.doctor:
        print(doctor())
        return
    if a.sessions:
        for p in sorted(SESS_DIR.glob("*.json")) if SESS_DIR.exists() else []:
            print(f"{p.stem}\t{len(json.loads(p.read_text())['messages']) // 2} exchanges")
        return
    if a.forget and a.session:
        _sess_path(a.session).unlink(missing_ok=True)

    prompt = " ".join(a.prompt).strip()
    block = stub = ""
    if not sys.stdin.isatty():
        data = sys.stdin.read()
        if data.strip():
            block, stub = ingest_stdin(data)
    interactive = a.interactive or (not prompt and not block and sys.stdin.isatty())
    if not prompt and not block and not interactive:
        if a.forget:
            return
        ap.print_usage(sys.stderr)
        sys.exit(2)

    chat_ = Chat(a.model, None if a.no_tools else TOOLS, a.session)
    if interactive:
        if not sys.stdout.isatty():
            sys.exit("interactive mode needs a terminal")
        if not sys.stdin.isatty():                      # data was piped in: re-attach the keyboard for readline
            fd = os.open("/dev/tty", os.O_RDONLY)
            os.dup2(fd, 0)
            os.close(fd)
            sys.stdin = open(0, "r", closefd=False)
        repl(chat_, (prompt, block, stub) if (prompt or block) else None)
        return

    out = Out("stream" if (sys.stdout.isatty() and not a.raw) else "quiet")
    try:
        answer = chat_.turn(prompt, out, block, stub)
    except urllib.error.URLError as e:
        out.stop()
        sys.exit(f"Cannot reach Ollama at {OLLAMA_URL} ({e.reason}). Is `ollama serve` running?")
    except KeyboardInterrupt:
        out.stop()
        sys.exit(130)
    except RuntimeError as e:
        out.stop()
        sys.exit(f"Ollama error: {e}")
    out.emit(answer)


if __name__ == "__main__":
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)   # `ask ... | head` should exit quietly
    main()
