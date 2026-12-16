import re
import os
from pathlib import Path

TOOL_OUT_MAX = 6000        # chars handed back to the model per tool call

DENY = [re.compile(p) for p in (
    r"(^|/)\.(ssh|gnupg|aws|kube|docker|netrc|password-store|mozilla)(/|$)",
    r"(^|/)\.config/(google-chrome|chromium|BraveSoftware|rclone|gh)(/|$)",
    r"(^|/)(shadow-?|gshadow-?|sudoers(\.d)?)(/|$)",
    r"(^|/)id_[a-z0-9]+$",
    r"\.(pem|key|kdbx|p12|pfx|gpg)$",
    r"(^|/)\.env(\.[\w-]+)?$",
    r"^/proc/[^/]+/(environ|mem)$",
    r"^/etc/(ssh/ssh_host_\w+_key|NetworkManager/system-connections|wpa_supplicant|iwd|ssl/private)",
    r"^/var/lib/iwd",
)]

def denied(p: str) -> bool:
    p = os.path.expanduser(p)
    return any(rx.search(p) for rx in DENY)


def safe_path(p: str) -> Path:
    rp = Path(os.path.expanduser(str(p))).resolve()
    if denied(str(rp)):
        raise PermissionError(f"{p}: path is on the deny list")
    return rp

def clip(s: str, n: int = TOOL_OUT_MAX) -> str:
    return s if len(s) <= n else s[:n] + f"\n...[truncated {len(s) - n} chars; narrow the query]"

def _rel(p: str) -> str:
    cwd = os.getcwd()
    return os.path.relpath(p) if p.startswith(cwd + os.sep) else p
