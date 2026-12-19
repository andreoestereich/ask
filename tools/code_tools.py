import ast
import os
import shutil
import subprocess
from pathlib import Path

from tools.lsp import SKIP_DIRS, _read_text, symbols, symbols_with_backend
from tools.safety import _rel, denied, safe_path

MAX_LINES = 150            # lines per read_lines/read_symbol call

def code_outline(path: str) -> str:
    """Compact map of a source file: symbols with line ranges, signatures, docstring first lines."""
    p = safe_path(path)
    if not p.is_file():
        return f"Not a file: {p}"
    syms, backend = symbols_with_backend(p)
    n = len(_read_text(p).splitlines())
    if not syms:
        return f"{p}: {n} lines, no symbols detected. Use grep_code or read_lines."
    out = [f"{_rel(str(p))} ({n} lines, {len(syms)} symbols, via {backend})"]
    for s in syms:
        doc = f"  # {s['doc']}" if s["doc"] else ""
        short = s["name"].rsplit(".", 1)[-1]
        text = s["sig"] if short in s["sig"] else f"{short}{s['sig']}"   # tree-sitter gives the whole header line
        label = "" if text.startswith(s["kind"]) else s["kind"] + " "
        out.append(f"{'  ' * s['depth']}L{s['start']}-{s['end']} {label}{text}{doc}")
    return "\n".join(out)


def read_lines(path: str, start: int = 1, end: int | None = None) -> str:
    """Numbered lines of a file. Negative start = last N lines. Max 150 lines per call."""
    p = safe_path(path)
    if not p.is_file():
        return f"Not a file: {p}"
    lines = _read_text(p).splitlines()
    total, start = len(lines), int(start)
    if start < 0:
        start, end = max(1, total + start + 1), total
    start = max(1, start)
    end = min(int(end) if end else start + MAX_LINES - 1, start + MAX_LINES - 1, total)
    if start > total:
        return f"{p} has only {total} lines."
    body = "\n".join(f"{i}\t{l[:240]}" for i, l in enumerate(lines[start - 1:end], start))
    more = f"\n...[{total - end} more lines; call again with start={end + 1}]" if end < total else ""
    return f"{_rel(str(p))} lines {start}-{end} of {total}\n{body}{more}"


def read_symbol(path: str, name: str) -> str:
    """Source of one function/class/method by name (use code_outline to find names)."""
    p = safe_path(path)
    if not p.is_file():
        return f"Not a file: {p}"
    syms = symbols(p)
    hits = [s for s in syms if s["name"] == name or s["name"].rsplit(".", 1)[-1] == name]
    if not hits:
        return f"No symbol '{name}'. Known: " + ", ".join(s["name"] for s in syms[:40])
    return "\n\n".join(read_lines(path, s["start"], s["end"]) for s in hits[:3])


def _assigned_names(target) -> list[str]:
    """Names assigned by a target, including tuple/list unpacking."""
    if isinstance(target, ast.Name):
        return [target.id]

    if isinstance(target, (ast.Tuple, ast.List)):
        return [
            name
            for item in target.elts
            for name in _assigned_names(item)
        ]

    if isinstance(target, ast.Starred):
        return _assigned_names(target.value)

    return []


def read_variable(path: str, name: str) -> str:
    """Read the source expression of a module variable or class attribute.

    Does not execute the target file.
    Qualified names (ClassName.attribute) disambiguate class attributes.
    """

    p = safe_path(path)

    if not p.is_file():
        return f"Not a file: {p}"

    if p.suffix not in (".py", ".pyi"):
        return "read_variable supports Python files only."

    src = _read_text(p)

    try:
        tree = ast.parse(src, filename=str(p))
    except SyntaxError as e:
        return f"Python syntax error at line {e.lineno}: {e.msg}"

    hits = []
    scopes = []

    class Visitor(ast.NodeVisitor):

        def visit_ClassDef(self, node):
            scopes.append(node.name)

            for statement in node.body:
                self.visit(statement)

            scopes.pop()

        # Do not inspect local variables inside functions.
        def visit_FunctionDef(self, node):
            pass

        def visit_AsyncFunctionDef(self, node):
            pass

        def visit_Lambda(self, node):
            pass

        def record(self, node, targets):
            for target in targets:
                for variable in _assigned_names(target):
                    qualified = ".".join(scopes + [variable])

                    matches = (
                        qualified == name
                        if "." in name
                        else variable == name
                    )

                    if matches:
                        hits.append({
                            "name": qualified,
                            "scope": ".".join(scopes) or "module",
                            "node": node,
                            "start": node.lineno,
                            "end": node.end_lineno,
                        })

        def visit_Assign(self, node):
            self.record(node, node.targets)

        def visit_AnnAssign(self, node):
            self.record(node, [node.target])

        def visit_AugAssign(self, node):
            self.record(node, [node.target])

    Visitor().visit(tree)

    if not hits:
        return f"No variable '{name}' found in {p.name}."

    out = [
        f"{_rel(str(p))}: {len(hits)} assignment(s) found for '{name}'"
    ]

    for hit in hits[:10]:
        node = hit["node"]
        source = ast.get_source_segment(src, node)

        if source is None:
            continue

        out.append(
            f"\n{hit['name']} [{hit['scope']}] "
            f"(lines {hit['start']}-{hit['end']}):"
        )

        lines = source.splitlines()

        for i, line in enumerate(lines[:MAX_LINES]):
            out.append(f"{hit['start'] + i}\t{line[:500]}")

        if len(lines) > MAX_LINES:
            out.append(
                f"...[{len(lines) - MAX_LINES} more lines; "
                f"use read_lines starting at "
                f"{hit['start'] + MAX_LINES}]"
            )

    if len(hits) > 10:
        out.append(f"\n...[{len(hits) - 10} more assignments]")

    return "\n".join(out)


def grep_code(pattern: str, path: str = ".", glob: str | None = None, ignore_case: bool = True,
              whole_word: bool = False) -> str:
    """Regex search in a file or directory tree. Returns file:line:text, capped."""
    p = safe_path(path)
    if shutil.which("rg"):
        cmd = ["rg", "-n", "--no-heading", "--max-columns", "200", "--max-columns-preview", "-m", "15"]
        if ignore_case: cmd.append("-i")
        if whole_word: cmd.append("-w")
        if glob: cmd += ["-g", glob]
        cmd += ["-e", pattern, "--", str(p)]
    else:
        cmd = ["grep", "-rnIE", "-m", "15"] + [f"--exclude-dir={d}" for d in SKIP_DIRS]
        if ignore_case: cmd.append("-i")
        if whole_word: cmd.append("-w")
        if glob: cmd.append(f"--include={glob}")
        cmd += ["-e", pattern, "--", str(p)]
    r = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=20, errors="replace")
    lines = [l[:240] for l in r.stdout.splitlines() if not denied(l.split(":", 1)[0])]
    if not lines:
        return "No matches." if r.returncode in (0, 1) else f"grep error: {r.stderr.strip()[:300]}"
    more = f"\n...[{len(lines) - 60} more matches]" if len(lines) > 60 else ""
    return "\n".join(lines[:60]) + more


def project_tree(path: str = ".", depth: int = 2) -> str:
    """Directory listing (skips .git, node_modules, venvs). Capped at 150 entries."""
    root = safe_path(path)
    out: list[str] = []

    def walk(d: Path, level: int):
        try:
            entries = sorted(os.scandir(d), key=lambda e: (not e.is_dir(), e.name))
        except OSError as e:
            out.append(f"{'  ' * level}[{e.strerror}]")
            return
        for e in entries:
            if len(out) >= 150:
                return
            if e.name in SKIP_DIRS or denied(e.path):
                continue
            out.append(f"{'  ' * level}{e.name}{'/' if e.is_dir() else ''}")
            if e.is_dir(follow_symlinks=False) and level + 1 < int(depth):
                walk(Path(e.path), level + 1)

    walk(root, 0)
    return f"{root}\n" + "\n".join(out) + ("\n...[capped at 150 entries]" if len(out) >= 150 else "")

