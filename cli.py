import atexit
import glob
import shutil
import os
import urllib.error

from tools.registry import TOOLS
from agent.session import Out
from tools.lsp import LSP_EXT, LSP_SERVERS, TS_LANG, lsp_argv, ts_dirs, ts_language
from agent.graph import Chat
from model.config import (
    MODEL,
    NUM_CTX,
    OLLAMA_URL,
    SESS_DIR,
    STATE,
)

REPL_HELP = """/clear            forget this conversation (and the saved session, if any)
/model [name]     show or switch model
/doctor           show detected tree-sitter parsers, language servers, helpers
/help             this text
/exit             quit (Ctrl-D works too)
Ctrl-C            interrupt the current answer; Tab completes /commands and paths"""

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

