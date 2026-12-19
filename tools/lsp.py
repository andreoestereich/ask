import ast
import atexit
import ctypes
import functools
import glob
import itertools
import json
import os
import re
import shlex
import shutil
import subprocess
import threading
import time
import warnings
from pathlib import Path
from urllib.parse import unquote, urlparse

from tools.safety import _rel, clip, denied, safe_path

CONF = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "ask"
SKIP_KINDS = {"variable", "local", "parameter", "externvar", "prototype", "label", "member", "field", "macro", "constant"}
RX_SYM = re.compile(
    r"^\s*(?:(?:export|pub(?:\([^)]*\))?|async|static|public|private|protected|final|default)\s+)*"
    r"(def|fn|func|function|class|struct|enum|trait|interface|impl|type)\s+([A-Za-z_][\w.:<>]*)"
    r"|^\s*(?:function\s+)?([A-Za-z_][\w-]*)\s*\(\)\s*\{"
)


# ---- LSP client (stdio JSON-RPC). One persistent server per (language, project root), started lazily.

LSP_EXT = {".py": "python", ".lua": "lua", ".c": "c", ".h": "c", ".cpp": "c", ".cc": "c", ".hpp": "c", ".rs": "rust",
           ".go": "go", ".ts": "ts", ".tsx": "ts", ".js": "ts", ".jsx": "ts", ".sh": "bash", ".bash": "bash",
           ".nix": "nix", ".zig": "zig"}
LSP_LANGID = {".py": "python", ".lua": "lua", ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".hpp": "cpp",
              ".rs": "rust", ".go": "go", ".ts": "typescript", ".tsx": "typescriptreact", ".js": "javascript",
              ".jsx": "javascriptreact", ".sh": "shellscript", ".bash": "shellscript", ".nix": "nix", ".zig": "zig"}
LSP_SERVERS = {"python": ["pyright-langserver --stdio", "basedpyright-langserver --stdio", "pylsp", "jedi-language-server"],
               "lua": ["lua-language-server"], "c": ["clangd"], "rust": ["rust-analyzer"], "go": ["gopls"],
               "ts": ["typescript-language-server --stdio"], "bash": ["bash-language-server start"],
               "nix": ["nixd", "nil"], "zig": ["zls"]}
ROOT_MARKERS = (".git", "pyproject.toml", "Cargo.toml", "go.mod", "package.json", "compile_commands.json",
                ".luarc.json", "setup.py", "flake.nix")
SYMKIND = {2: "module", 3: "namespace", 5: "class", 6: "method", 9: "constructor", 10: "enum", 11: "interface",
           12: "function", 23: "struct", 22: "enum-member"}

# ----------------------------------------------------------------------------- outline backends
# Every backend returns [{name, kind, start, end, sig, doc, depth}] (1-based inclusive lines).
# Order: python ast -> tree-sitter (nvim parsers) -> LSP documentSymbol -> ctags -> regex.

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "target", "dist", "build", ".mypy_cache"}



# ---- tree-sitter, using the parser .so files that nvim-treesitter already compiled for you

TS_LANG = {".py": "python", ".lua": "lua", ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp",
           ".hpp": "cpp", ".rs": "rust", ".go": "go", ".js": "javascript", ".mjs": "javascript",
           ".jsx": "javascript", ".ts": "typescript", ".tsx": "tsx", ".sh": "bash", ".bash": "bash",
           ".zsh": "bash", ".java": "java", ".rb": "ruby", ".nix": "nix", ".zig": "zig"}
TS_DEF = {"function_definition", "function_declaration", "function_item", "method_definition", "method_declaration",
          "class_definition", "class_declaration", "class_specifier", "struct_specifier", "enum_specifier",
          "struct_item", "enum_item", "impl_item", "trait_item", "interface_declaration", "type_spec", "mod_item",
          "namespace_definition", "method", "singleton_method", "class", "module"}
_ts_keepalive: list = []


def ts_dirs() -> list[str]:
    h = str(Path.home())
    pats = [*filter(None, os.environ.get("ASK_TS_DIRS", "").split(":")),
            f"{h}/.local/share/nvim/site/parser", f"{h}/.local/share/nvim/lazy/*/parser",
            f"{h}/.local/share/nvim/site/pack/*/*/*/parser", f"{h}/.local/share/nvim/*/nvim-treesitter/parser",
            "/usr/lib/nvim/parser", "/usr/share/nvim/runtime/parser", "/usr/lib/tree_sitter"]
    return [d for pat in pats for d in glob.glob(pat) if os.path.isdir(d)]


@functools.cache
def ts_language(lang: str):
    try:
        import tree_sitter as ts
    except ImportError:
        return None
    sym = f"tree_sitter_{lang.replace('-', '_')}"
    for d in ts_dirs():
        for cand in (f"{d}/{lang}.so", f"{d}/libtree-sitter-{lang}.so"):
            if not os.path.exists(cand):
                continue
            try:
                lib = ctypes.CDLL(cand)
                fn = getattr(lib, sym)
                fn.restype = ctypes.c_void_p
                ptr = fn()
                _ts_keepalive.append(lib)
                try:  # modern py-tree-sitter wants a capsule; older ones take the int
                    cap_new = ctypes.pythonapi.PyCapsule_New
                    cap_new.restype, cap_new.argtypes = ctypes.py_object, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
                    return ts.Language(cap_new(ptr, b"tree_sitter.Language", None))
                except Exception:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        return ts.Language(ptr)
            except Exception:
                continue
    return None


def _ts_name(n) -> str | None:
    for f in ("name",):
        x = n.child_by_field_name(f)
        if x is not None:
            return x.text.decode("utf-8", "replace")
    d = n.child_by_field_name("declarator")          # C / C++
    for _ in range(6):
        if d is None:
            break
        if d.type in ("identifier", "field_identifier", "qualified_identifier", "destructor_name", "operator_name"):
            return d.text.decode("utf-8", "replace")
        d = d.child_by_field_name("declarator") or (d.named_children[0] if d.named_children else None)
    if n.type == "impl_item":                         # Rust: impl Foo { ... }
        x = n.child_by_field_name("type")
        return x.text.decode("utf-8", "replace") if x is not None else None
    return None



def _py_symbols(p: Path, src: str) -> list[dict]:
    if p.suffix != ".py":
        return []
    out: list[dict] = []

    def visit(node, prefix="", depth=0):
        for n in ast.iter_child_nodes(node):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                is_cls = isinstance(n, ast.ClassDef)
                sig = ""
                if not is_cls:
                    sig = f"({ast.unparse(n.args)})" + (f" -> {ast.unparse(n.returns)}" if n.returns else "")
                start = min([d.lineno for d in n.decorator_list] + [n.lineno])
                out.append({"name": prefix + n.name,
                            "kind": "class" if is_cls else "def",
                            "start": start, 
                            "end": n.end_lineno,
                            "sig": sig[:100],
                            "doc": (ast.get_docstring(n) or "").split("\n")[0][:80],
                            "depth": depth
                            })
                if is_cls:
                    visit(n, prefix + n.name + ".", depth + 1)

    visit(ast.parse(src))
    return out

def _ts_symbols(p: Path, src: str) -> list[dict]:
    lang = TS_LANG.get(p.suffix)
    L = ts_language(lang) if lang else None
    if L is None:
        return []
    import tree_sitter as ts
    try:
        parser = ts.Parser(L)
    except TypeError:
        parser = ts.Parser()
        # parser.Language(L)
    raw = src.encode("utf-8")
    tree = parser.parse(raw)
    lines = src.splitlines()
    out: list[dict] = []

    def walk(n, prefix, depth):
        for c in n.children:
            if c.type in TS_DEF and depth < 3 and not (c.type.endswith("_specifier") and c.child_by_field_name("body") is None):
                nm = _ts_name(c)
                if nm:
                    q = prefix + nm
                    (sr, _), (er, ec) = c.start_point, c.end_point
                    kind = re.sub(r"_(definition|declaration|item|specifier|spec)$", "", c.type)
                    out.append({"name": q,
                                "kind": kind,
                                "start": sr + 1,
                                "end": er + (1 if ec > 0 else 0),
                                "sig": lines[sr].strip()[:100],
                                "doc": "", 
                                "depth": depth})
                    walk(c, q + ".", depth + 1)
                    continue
            walk(c, prefix, depth)

    walk(tree.root_node, "", 0)
    return out

def _read_text(p: Path) -> str:
    if p.stat().st_size > 50_000_000:
        raise ValueError("file > 50MB; use grep_code")
    data = p.read_bytes()
    if b"\0" in data[:4096]:
        raise ValueError("binary file")
    return data.decode("utf-8", "replace")


def _lsp_overrides() -> dict:
    try:
        return json.loads((CONF / "lsp.json").read_text())
    except (OSError, ValueError):
        return {}


class LSP:
    def __init__(self, argv: list[str], root: Path):
        self.argv, self.root = argv, root
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=root)
        self.ids, self.waiters, self.wlock = itertools.count(1), {}, threading.Lock()
        self.diags: dict = {}
        self.diag_evt: dict = {}
        self.versions: dict = {}
        threading.Thread(target=self._read, daemon=True).start()
        r = self.request("initialize", {
            "processId": os.getpid(), "rootUri": root.as_uri(), "workspaceFolders": [{"uri": root.as_uri(), "name": root.name}],
            "capabilities": {"textDocument": {
                "documentSymbol": {"hierarchicalDocumentSymbolSupport": True},
                "hover": {"contentFormat": ["plaintext", "markdown"]},
                "definition": {"linkSupport": True}, "references": {}, "publishDiagnostics": {}},
                "workspace": {"symbol": {}, "configuration": True}}}, timeout=45)
        self.caps = (r or {}).get("capabilities", {})
        self.notify("initialized", {})

    def _send(self, msg: dict):
        if self.proc.stdin is None:
            return

        body = json.dumps(msg).encode()
        with self.wlock:
            self.proc.stdin.write(f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
            self.proc.stdin.flush()

    def _read(self):
        f = self.proc.stdout
        if f is None:
            return
        while True:
            length = None
            while True:
                line = f.readline()
                if not line:
                    for w in list(self.waiters.values()):
                        w["msg"] = {"error": {"message": "language server exited"}}
                        w["evt"].set()
                    return
                line = line.strip()
                if not line:
                    break
                if line.lower().startswith(b"content-length:"):
                    length = int(line.split(b":")[1])
            if length is None:
                continue
            try:
                self._dispatch(json.loads(f.read(length)))
            except Exception:
                continue

    def _dispatch(self, msg: dict):
        if "method" in msg and "id" in msg:           # server -> client request: answer politely
            res = [None] * len(msg.get("params", {}).get("items", [])) if msg["method"] == "workspace/configuration" else None
            self._send({"jsonrpc": "2.0", "id": msg["id"], "result": res})
        elif "id" in msg:
            w = self.waiters.pop(msg["id"], None)
            if w:
                w["msg"] = msg
                w["evt"].set()
        elif msg.get("method") == "textDocument/publishDiagnostics":
            uri = msg["params"]["uri"]
            self.diags[uri] = msg["params"]["diagnostics"]
            if uri in self.diag_evt:
                self.diag_evt[uri].set()

    def notify(self, method: str, params: dict):
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def request(self, method: str, params: dict, timeout: float = 25):
        if self.proc.poll() is not None:
            raise RuntimeError("language server exited")
        i = next(self.ids)
        w = {"evt": threading.Event()}
        self.waiters[i] = w
        self._send({"jsonrpc": "2.0", "id": i, "method": method, "params": params})
        if not w["evt"].wait(timeout):
            self.waiters.pop(i, None)
            raise TimeoutError(f"{method} timed out after {timeout:.0f}s (server may still be indexing; retry or use grep_code)")
        m = w["msg"]
        if "error" in m:
            raise RuntimeError(m["error"].get("message", "LSP error"))
        return m.get("result")

    def open_file(self, p: Path) -> str:
        uri, text, mt = p.as_uri(), _read_text(p), p.stat().st_mtime_ns
        prev = self.versions.get(uri)
        if prev is None:
            self.diag_evt[uri] = threading.Event()
            self.versions[uri] = (1, mt)
            self.notify("textDocument/didOpen", {"textDocument": {
                "uri": uri, "languageId": LSP_LANGID.get(p.suffix, "plaintext"), "version": 1, "text": text}})
        elif prev[1] != mt:
            self.diag_evt[uri] = threading.Event()
            self.versions[uri] = (prev[0] + 1, mt)
            self.notify("textDocument/didChange", {"textDocument": {"uri": uri, "version": prev[0] + 1},
                                                   "contentChanges": [{"text": text}]})
        return uri

    def close(self):
        try:
            self.request("shutdown", {}, timeout=2)
            self.notify("exit", {})
        except Exception:
            pass
        self.proc.terminate()


_servers: dict = {}


def project_root(p: Path) -> Path:
    for d in [p.parent, *p.parent.parents]:
        if any((d / m).exists() for m in ROOT_MARKERS):
            return d
    return Path.cwd()


def lsp_argv(ext: str) -> tuple[str | None, list[str] | None, list[str]]:
    key = LSP_EXT.get(ext)
    cands = _lsp_overrides().get(key) or LSP_SERVERS.get(key, [])
    argv = next((shlex.split(c) for c in cands if shutil.which(shlex.split(c)[0])), None)
    return key, argv, cands


def get_lsp(p: Path) -> LSP:
    key, argv, cands = lsp_argv(p.suffix)
    if not key:
        raise RuntimeError(f"no language-server mapping for '{p.suffix}'; use grep_code")
    if not argv:
        raise RuntimeError(f"no language server installed for {key} (tried: {', '.join(cands)}). "
                           f"Add one to ~/.config/ask/lsp.json or use grep_code")
    root = project_root(p)
    k = (key, str(root))
    srv = _servers.get(k)
    if srv is None or srv.proc.poll() is not None:
        srv = _servers[k] = LSP(argv, root)
    return srv


@atexit.register
def _shutdown_servers():
    for s in _servers.values():
        s.close()


def _flatten_lsp_symbols(items: list, prefix="", depth=0) -> list[dict]:
    out = []
    for it in items or []:
        if "range" in it:                              # DocumentSymbol (hierarchical)
            r, nm, kids = it["range"], it["name"], it.get("children")
        else:                                          # SymbolInformation (flat)
            r, nm, kids = it["location"]["range"], (it.get("containerName", "") + "." if it.get("containerName") else "") + it["name"], None
        if it.get("kind") in SYMKIND:
            q = prefix + nm
            out.append({"name": q,
                        "kind": SYMKIND[it["kind"]],
                        "start": r["start"]["line"] + 1,
                        "end": r["end"]["line"] + (1 if r["end"]["character"] > 0 else 0),
                        "sig": (it.get("detail") or "")[:100],
                        "doc": "",
                        "depth": depth})
            if kids:
                out += _flatten_lsp_symbols(kids, q + ".", depth + 1)
        elif kids:
            out += _flatten_lsp_symbols(kids, prefix, depth)
    return sorted(out, key=lambda s: s["start"]) if depth == 0 else out


def _lsp_symbols(p: Path, src: str) -> list[dict]:
    srv = get_lsp(p)
    uri = srv.open_file(p)
    return _flatten_lsp_symbols(srv.request("textDocument/documentSymbol", {"textDocument": {"uri": uri}}, timeout=30))


def _ctags_symbols(p: Path, src: str) -> list[dict]:
    if not shutil.which("ctags"):
        return []
    r = subprocess.run(["ctags", "--output-format=json", "--fields=+neKS", "-o", "-", str(p)],
                       check= False, capture_output=True, text=True, timeout=15, errors="replace")
    syms = []
    for line in r.stdout.splitlines():
        try:
            t = json.loads(line)
        except json.JSONDecodeError:
            continue
        if t.get("_type") != "tag" or t.get("kind") in SKIP_KINDS:
            continue
        name = (t["scope"] + "." if t.get("scope") else "") + t["name"]
        syms.append({"name": name,
                     "kind": t.get("kind", "?"),
                     "start": t["line"],
                     "end": t.get("end", t["line"]),
                     "sig": (t.get("signature") or "")[:100],
                     "doc": "",
                     "depth": name.count(".")})
    return sorted(syms, key=lambda s: s["start"])


def _regex_symbols(p: Path, src: str) -> list[dict]:
    lines = src.splitlines()
    syms = []
    for i, line in enumerate(lines, 1):
        m = RX_SYM.match(line)
        if m:
            syms.append({"name": m.group(2) or m.group(3),
                         "kind": m.group(1) or "func",
                         "start": i,
                         "end": i,
                         "sig": "",
                         "doc": "",
                         "depth": 1 if line[:1].isspace() else 0})
    for a, b in zip(syms, syms[1:] + [{"start": len(lines) + 1}]):
        a["end"] = b["start"] - 1
    return syms


BACKENDS = [("ast", _py_symbols), ("tree-sitter", _ts_symbols), ("lsp", _lsp_symbols),
            ("ctags", _ctags_symbols), ("regex", _regex_symbols)]
_sym_cache: dict = {}


def symbols_with_backend(p: Path) -> tuple[list[dict], str]:
    key = (str(p), p.stat().st_mtime_ns)
    if key in _sym_cache:
        return _sym_cache[key]
    src = _read_text(p)
    for name, fn in BACKENDS:
        try:
            syms = fn(p, src)
        except Exception:
            continue
        if syms:
            _sym_cache[key] = (syms, name)
            return syms, name
    return [], "none"


def symbols(p: Path) -> list[dict]:
    return symbols_with_backend(p)[0]

# ---- semantic navigation through the language server

_line_cache: dict = {}


def _src_line(path: str, n: int) -> str:
    try:
        lines = _line_cache.get(path) or _line_cache.setdefault(path, _read_text(Path(path)).splitlines())
        return lines[n].strip()[:140]
    except Exception:
        return ""


def _fmt_loc(uri: str, rng: dict) -> str | None:
    p = unquote(urlparse(uri).path)
    if denied(p):
        return None
    n = rng["start"]["line"]
    return f"{_rel(p)}:{n + 1}: {_src_line(p, n)}"


def _locate(p: Path, symbol: str, line) -> tuple[int, int]:
    """Find (line0, col0) of `symbol` so the model never has to supply coordinates."""
    text = _read_text(p).splitlines()
    last = symbol.rsplit(".", 1)[-1]
    rx = re.compile(rf"(?<!\w){re.escape(last)}(?!\w)")
    if line:
        l = int(line) - 1
        m = rx.search(text[l]) if 0 <= l < len(text) else None
        if not m:
            raise ValueError(f"'{last}' not found on line {line}")
        return l, m.start()
    for s in symbols(p):                               # prefer the definition line from the outline
        if s["name"].rsplit(".", 1)[-1] == last:
            for i in range(s["start"] - 1, min(s["end"], s["start"] + 5)):
                m = rx.search(text[i])
                if m:
                    return i, m.start()
    for i, t in enumerate(text):
        m = rx.search(t)
        if m:
            return i, m.start()
    raise ValueError(f"'{last}' not found in {p.name}")


def _pick_source(p: Path) -> Path:
    if p.is_file():
        return p
    for root, dirs, files in os.walk(p):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        if root[len(str(p)):].count(os.sep) > 3:
            continue
        for f in sorted(files):
            if lsp_argv(Path(f).suffix)[1]:            # only files whose language server is installed
                return Path(root) / f
    raise RuntimeError("no source file with an installed language server found under that path")


def lsp(action: str, symbol: str = "", path: str = ".", line: int | None = None) -> str:
    """Language-server queries: definition | references | hover | diagnostics | find_symbol."""
    action = action.lower().replace("-", "_").replace("workspace_symbol", "find_symbol")
    _line_cache.clear()
    p = _pick_source(safe_path(path))
    srv = get_lsp(p)
    uri = srv.open_file(p)
    if action == "find_symbol":
        res = []
        for _ in range(4):                              # servers answer empty until the first analysis pass ends
            res = srv.request("workspace/symbol", {"query": symbol}) or []
            if res:
                break
            time.sleep(1.5)
        rows = []
        for r in res[:40]:
            loc = r.get("location", {})
            f = _fmt_loc(loc["uri"], loc["range"]) if "range" in loc else _rel(unquote(urlparse(loc.get("uri", "")).path))
            if f:
                rows.append(f"{r['name']} ({SYMKIND.get(r.get('kind'), 'sym')}) {f}")
        return "\n".join(rows) or f"No symbols matching '{symbol}' (server may still be indexing)."
    if action == "diagnostics":
        evt = srv.diag_evt.get(uri)
        if evt:
            evt.wait(8)
        ds = srv.diags.get(uri, [])
        sev = {1: "error", 2: "warning", 3: "info", 4: "hint"}
        rows = [f"L{d['range']['start']['line'] + 1}:{d['range']['start']['character'] + 1} [{sev.get(d.get('severity'), '?')}] "
                f"{d['message'].splitlines()[0][:200]}" + (f" ({d['code']})" if d.get("code") else "") for d in ds[:40]]
        return "\n".join(rows) or "No diagnostics reported."
    if action not in ("definition", "references", "hover"):
        return "Unknown action. Use: definition, references, hover, diagnostics, find_symbol."
    if not symbol:
        return "Provide `symbol`."
    l, c = _locate(p, symbol, line)
    pos = {"textDocument": {"uri": uri}, "position": {"line": l, "character": c}}
    if action == "hover":
        h = srv.request("textDocument/hover", pos)
        if not h:
            return "No hover info."
        cont = h["contents"]
        if isinstance(cont, list):
            cont = "\n".join(x if isinstance(x, str) else x.get("value", "") for x in cont)
        elif isinstance(cont, dict):
            cont = cont.get("value", "")
        return clip(cont.strip(), 1200)
    if action == "definition":
        res = srv.request("textDocument/definition", pos) or []
        res = res if isinstance(res, list) else [res]
        rows = [_fmt_loc(r.get("targetUri") or r["uri"], r.get("targetSelectionRange") or r["range"]) for r in res[:10]]
        return "\n".join(r for r in rows if r) or "No definition found."
    res = srv.request("textDocument/references", {**pos, "context": {"includeDeclaration": True}}) or []
    rows = [r for r in (_fmt_loc(x["uri"], x["range"]) for x in res) if r]
    more = f"\n...[{len(rows) - 40} more]" if len(rows) > 40 else ""
    return (f"{len(rows)} references to '{symbol}':\n" + "\n".join(rows[:40]) + more) if rows else "No references found."


