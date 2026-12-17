#!/usr/bin/env python3
"""ask - local-LLM helper (Ollama): REPL, sessions, tree-sitter + LSP code navigation, read-only system tools.

  ask                                   # interactive (readline), like your xml parser
  ask -s wifi                           # interactive, memory persisted under the name "wifi"
  ask "why is my wifi dropping?"        # one-shot
  journalctl -b -p err | ask -i -s wifi "anything stand out?"   # pipe in, then keep chatting
  ask --doctor                          # what tree-sitter parsers / language servers / tools were found

Deps: python-rich (markdown rendering). Optional: python-tree-sitter (parsers borrowed from your nvim), ripgrep, universal-ctags.
Language servers are whatever you already have for nvim; override in ~/.config/ask/lsp.json.
"""
from __future__ import annotations

from model.ollama import Chat
from tools.safety import clip
from tools.lsp import ts_dirs, TS_LANG, ts_language, LSP_SERVERS, lsp_argv, LSP_EXT
from tools.registry import TOOLS
import os

from model.config import (
        OLLAMA_URL,
        MODEL,
        SESS_DIR,
        HIST_BUDGET_TOK,
        STDIN_INLINE_MAX,
        CACHE,
        NUM_CTX,
        STATE,
        )

from agent.session import Out, _sess_path, ingest_stdin

import atexit
import glob
import argparse
import inspect
import itertools
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import unquote, urlparse
import ast
import json
from pathlib import Path


# ----------------------------------------------------------------------------- doctor + REPL



def doctor() -> str:
    L = []
    try:
        import tree_sitter
        L.append(f"py-tree-sitter: {getattr(tree_sitter, '__version__', 'installed')}")
    except ImportError:
        L.append("py-tree-sitter: NOT installed -> outlines fall back to LSP/ctags/regex "
                 "(Arch: pacman -S python-tree-sitter, or pip install tree-sitter in a venv)")
    dirs = ts_dirs()
    L.append("parser dirs: " + (", ".join(dirs) if dirs else "none found (set ASK_TS_DIRS=dir1:dir2)"))
    L.append("tree-sitter parsers loadable: " + ", ".join(
        f"{l}{'' if ts_language(l) else '(x)'}" for l in sorted(set(TS_LANG.values()))))
    L.append("language servers:")
    for key in LSP_SERVERS:
        _, argv, cands = lsp_argv(next(e for e, k in LSP_EXT.items() if k == key))
        L.append(f"  {key:7} {' '.join(argv) if argv else '-  (tried: ' + ', '.join(cands) + ')'}")
    L.append("tools: " + ", ".join(f"{t}={'yes' if shutil.which(t) else 'no'}" for t in ("rg", "ctags")))
    L.append(f"ollama: {OLLAMA_URL}  model: {MODEL}  num_ctx: {NUM_CTX}")
    return "\n".join(L)


REPL_HELP = """/clear            forget this conversation (and the saved session, if any)
/model [name]     show or switch model
/doctor           show detected tree-sitter parsers, language servers, helpers
/help             this text
/exit             quit (Ctrl-D works too)
Ctrl-C            interrupt the current answer; Tab completes /commands and paths"""


def setup_readline():
    import readline
    STATE.mkdir(parents=True, exist_ok=True)
    hist = STATE / "history"
    try:
        readline.read_history_file(hist)
    except OSError:
        pass
    readline.set_history_length(2000)
    atexit.register(lambda: readline.write_history_file(hist))
    cmds = ["/clear", "/model", "/doctor", "/help", "/exit"]

    def complete(text, n):
        if readline.get_line_buffer().startswith("/") and " " not in readline.get_line_buffer():
            opts = [c for c in cmds if c.startswith(text)]
        else:
            opts = [o + ("/" if os.path.isdir(o) else "") for o in glob.glob(os.path.expanduser(text) + "*")]
        return opts[n] if n < len(opts) else None

    readline.set_completer(complete)
    readline.set_completer_delims(" \t\n")
    readline.parse_and_bind("tab: complete")


def repl(chat: Chat, first: tuple[str, str, str] | None = None):
    setup_readline()
    out = Out("stream")
    tag = f" session={chat.session}" if chat.session else ""
    print(f"\033[90mask: {chat.model}{tag}  ctx={NUM_CTX}  cwd={os.getcwd()}\n/help for commands, Ctrl-D to quit\033[0m\n")
    prompt_str = "\001\033[1;34m\002" + (f"{chat.session}" if chat.session else "ask") + ">\001\033[0m\002 "
    pending = first
    while True:
        if pending:
            prompt, block, stub = pending
            pending = None
        else:
            try:
                prompt, block, stub = input(prompt_str).strip(), "", ""
            except EOFError:
                print()
                break
            except KeyboardInterrupt:
                print()
                continue
            if not prompt:
                continue
            if prompt.startswith("/"):
                cmd, _, arg = prompt.partition(" ")
                if cmd in ("/exit", "/quit", "/q"):
                    break
                elif cmd == "/clear":
                    chat.clear()
                    print("\033[90m[memory cleared]\033[0m\n")
                elif cmd == "/model":
                    if arg.strip():
                        chat.model = arg.strip()
                    print(f"\033[90m[model: {chat.model}]\033[0m\n")
                elif cmd == "/doctor":
                    print(doctor() + "\n")
                elif cmd == "/help":
                    print(REPL_HELP + "\n")
                else:
                    print(f"\033[90m[unknown command {cmd}; /help]\033[0m\n")
                continue
        try:
            print("\033[1;32mAssistant:\033[0m")
            out.emit(chat.turn(prompt, out, block, stub))
        except KeyboardInterrupt:
            out.stop()
            print("\n\033[90m[interrupted]\033[0m\n")
        except urllib.error.URLError as e:
            out.stop()
            print(f"\n\033[1;31m[error]\033[0m cannot reach Ollama at {OLLAMA_URL}: {e.reason}\n")
        except Exception as e:
            out.stop()
            print(f"\n\033[1;31m[error]\033[0m {e}\n")


# ----------------------------------------------------------------------------- main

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
