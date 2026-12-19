import inspect
import json
from dataclasses import dataclass
from typing import Any

from tools.code_tools import (
    code_outline,
    grep_code,
    project_tree,
    read_lines,
    read_symbol,
    read_variable,
)
from tools.lsp import lsp
from tools.run_readonly import RO, run_readonly
from tools.safety import clip


def _t(name, desc, props, req=()):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": list(req)}}}


_s = lambda d: {"type": "string", "description": d}
_i = lambda d: {"type": "integer", "description": d}

lsp_tool_description = """
lsp Query language server for semantic information about code:
 • definition: Find where a symbol is defined
 • references: Find all uses of a symbol
 • hover: Get type information and documentation
 • diagnostics: Show errors and warnings
 • find_symbol: Search for symbols by name across the project
"""

TOOLS = [
    _t("code_outline", "Compact map of a source file showing symbols with line ranges, signatures, and docstring first lines. Use this to understand the structure of a file before reading specific functions.",
       {"path": _s("file path")}, ["path"]),
    _t("read_symbol", "Get the source code of one function, class, or method by name. First use code_outline to find symbol names, then call read_symbol with the path and symbol name.",
       {"path": _s("file path"), "name": _s("symbol name from code_outline")}, ["path", "name"]),
    _t(
    "read_variable",
    "Read the original source expression of a variable or class "
    "attribute without executing the file. Use this tool DIRECTLY "
    "when asked to inspect variable contents. Do not use read_lines "
    "or grep_code to reconstruct variable assignments.",
    {
        "path": _s("Python source file"),
        "name": _s("variable name or qualified class attribute"),
    },
    ["path", "name"],
),
    _t("read_lines", "Numbered lines from a file (max 150). Negative start = last N lines (good for logs).",
       {"path": _s("file path"), "start": _i("first line, or -N for tail"), "end": _i("last line")}, ["path"]),
    _t("grep_code", "Search for text patterns in files using regex. Returns matches in file:line:text format, capped at 60 results. Useful for finding code snippets or specific patterns across files.",
       {"pattern": _s("regex"), "path": _s("file or dir, default ."), "glob": _s("e.g. *.py")}, ["pattern"]),
    _t("project_tree", "Directory listing, junk dirs skipped.", {"path": _s("dir, default ."), "depth": _i("default 2")}),
    _t("lsp", lsp_tool_description,
       {"action": {"type": "string", "enum": ["definition", "references", "hover", "diagnostics", "find_symbol"]},
        "path": _s("file (or any file/dir in the project for find_symbol)"),
        "symbol": _s("symbol NAME (or search text for find_symbol)"),
        "line": _i("optional: line where the symbol appears, to disambiguate")}, ["action", "path"]),
    _t("run_readonly",
       "Execute one whitelisted read-only system command (no pipes/shell). Filter output with grep   parameter and limit to last tail lines. Safe for system information queries. Allowed: " + ", ".join(sorted(RO)) + ". "
       "Examples: 'journalctl -u NetworkManager -b -p warning', 'pacman -Qi linux', 'systemctl status sshd', 'ip -br addr'.",
       {"command": _s("single command, no pipes"), "grep": _s("regex to filter output lines"),
        "tail": _i("keep last N lines, default 150")}, ["command"]),
]
FUNCS = {f.__name__: f for f in (code_outline, read_symbol, read_variable, read_lines, grep_code, project_tree, lsp, run_readonly)}
ALIASES = {"file": "path", "file_path": "path", "filepath": "path", "filename": "path", "symbol_name": "symbol",
           "function": "symbol", "start_line": "start", "end_line": "end", "query": "pattern", "cmd": "command",
           "directory": "path", "dir": "path", "line_number": "line"}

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


def call_tool(name: str, args: dict) -> str:
    fn = FUNCS.get(name)
    if not fn:
        return f"Unknown tool '{name}'. Available: {', '.join(FUNCS)}"
    params = inspect.signature(fn).parameters
    kw = {}
    for k, v in args.items():
        k2 = k if k in params else ALIASES.get(k, k)
        if k == "name" and name == "lsp":              # models often say name= for symbol=
            k2 = "symbol"
        if k2 in params:
            kw[k2] = v
    try:
        return clip(str(fn(**kw)))
    except TypeError as e:
        return f"Bad arguments: {e}"
    except Exception as e:  # tools must never crash the loop
        return f"Error: {e}"


