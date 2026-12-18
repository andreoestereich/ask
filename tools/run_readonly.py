import re
import shlex
import os
import subprocess

from tools.safety import denied

GIT_READONLY = {
    "status",
    "diff",
    "log",
    "show",
    "branch",
    "rev-parse",
    "ls-files",
    "grep",
    "blame",
}

def _spec(flags="", vflags="", sub=None, deny=""):
    return dict(flags=set(flags.split()) | set(vflags.split()), vflags=set(vflags.split()),
                sub=set(sub.split()) if sub else None, deny=set(deny.split()))

import logging

# Configure once at startup
logging.basicConfig(
    filename="app.log",
    filemode="a",          # "a" to append (default), "w" to overwrite on each run
    encoding="utf-8",
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

logger = logging.getLogger(__name__)

RO = {
    "date": _spec(),
    "ls": _spec("-la -lh -lt -S"),
    "stat": _spec(),
    "journalctl": _spec("-b -k -r -e -x -q -a --no-pager --system --user --boot --reverse --dmesg --all --list-boots",
                        "-u -n -p -g -o -t -S -U --since --until --unit --user-unit --priority --lines --grep --output"),
    "systemctl": _spec("--failed --no-pager --user --system -a --all -l --full --no-legend --value",
                       "-t --type --state -p --property -n --lines",
                       sub="status is-active is-enabled is-failed list-units list-unit-files list-timers "
                           "list-dependencies list-sockets show cat"),
    "coredumpctl": _spec("--no-pager -r --reverse", "--since --until -n --lines", sub="list info"),
    "ip": _spec("-s -4 -6 -br -brief -o -j -p -d -details -stats -statistics -c",
                sub="a addr address l link r route n neigh neighbor neighbour rule maddr",
                deny="add del delete change replace flush set append save restore exec"),
    "ss": _spec("-t -u -l -n -p -a -4 -6 -s -o -e -i -H -x -w -r -m"),
    "lsblk": _spec("-f -a -p -l -b -J -d -t -m -n -O", "-o -e"),
    "df": _spec("-h -T -i -a -H -P", "-x -t --output"),
    "free": _spec("-h -m -g -w -t -b -k --human --wide"),
    "findmnt": _spec("-l -n -D -J -A -R --real -k -u -c", "-o -t -O"),
    "uname": _spec("-a -r -m -s -n -v -o -p -i"),
    "uptime": _spec("-p -s"),
    "lscpu": _spec("-e -J"),
    "git": _spec(sub=" ".join(GIT_READONLY)),
    "lsmod": _spec(),
    "radeontop": _spec(vflags="-d -l"),
    "lspci": _spec("-k -nn -v -vv -t -D", "-s -d"),
    "lsusb": _spec("-t -v"),
    "dmesg": _spec("-T -H -k -x", "-l --level"),
    "ps": _spec("-e -f -a -x -A -w -ww -H --forest -l -j -y", "-u -o -C -p --sort -U"),
    "pgrep": _spec("-a -l -f -x -c -i", "-u"),
    "hostnamectl": _spec(sub="status"),
    "timedatectl": _spec(sub="status show"),
    "resolvectl": _spec("--no-pager", sub="status statistics"),
    "sensors": _spec("-A -f -j"),
    "ollama": _spec("--modelfile --parameters --template --system --license --verbose", sub="list ps show"),
    "wpctl": _spec(sub="status inspect"),
    "pactl": _spec(sub="info list"),
    "which": _spec("-a"),
    "whoami": _spec(),
    "id": _spec(),
    "pacman": None,  # special-cased below
}

def validate(cmd: str, args: list[str]) -> str | None:
    """Return an error string if args are not provably read-only, else None."""
    help_requested = "--help" in args
    args = [a for a in args if a != "--help"]

    if cmd == "git":
        if not args[0] in GIT_READONLY:
            return "git can only be used with" + " ".join(GIT_READONLY)
        arg_str = " ".join(args)
        logger.info("git called for "+arg_str)
        return None
        if re.match(r"^status*", arg_str):
            return None
        if re.match(r"^diff*", arg_str):
            return None
        if re.match(r"^log*", arg_str):
            return None
        if re.match(r"show*", arg_str):
            return None
        if re.fullmatch(r"branch(?:\s+(?:--list|--all|--show-current))*", arg_str):
            return None
        if re.fullmatch(r"ls-files(?:\s+(?:--cached|--others|--exclude-standard))*", arg_str):
            return None
        if re.fullmatch(r"grep(?:\s+-(?:n|i|e|F))*", arg_str):
            return None
        if re.fullmatch(r"blame(?:\s+-(?:L|w))*", arg_str):
            return None

        return f"forbiden flags for git {args[0]}"

    if cmd == "pacman":
        if not args:
            return None if help_requested else (
                "pacman: only query ops allowed (-Q*, -Si, -Ss, -Sg, -Sl)"
            )
        if not args or not re.fullmatch(r"-(Q[a-z]*|Si|Ss|Sg|Sl)", args[0]):
            return "pacman: only query ops allowed (-Q*, -Si, -Ss, -Sg, -Sl)"
        if any(a.startswith("-") and not re.fullmatch(r"-\d+", a) for a in args[1:]):
            return "pacman: extra flags not allowed; pass package names only"
        pos = args[1:]
    else:
        spec, pos, i = RO[cmd], [], 0
        while i < len(args):
            a = args[i]
            if a == "--":
                pos += args[i + 1:]
                break
            if a.startswith("--"):
                name = a.split("=", 1)[0]
                if name not in spec["flags"]:
                    return f"{cmd}: flag {name} not allowed"
                if name in spec["vflags"] and "=" not in a:
                    i += 1
            elif a.startswith("-") and len(a) > 1 and not re.fullmatch(r"-\d+", a):
                if a in spec["flags"]:
                    if a in spec["vflags"]:
                        i += 1
                elif not all(f"-{c}" in spec["flags"] and f"-{c}" not in spec["vflags"] for c in a[1:]):
                    return f"{cmd}: flag {a} not allowed"
            else:
                pos.append(a)
            i += 1
        if spec["sub"] is not None and pos and pos[0] not in spec["sub"]:
            return f"{cmd}: subcommand '{pos[0]}' not allowed (allowed: {', '.join(sorted(spec['sub']))})"
        if (
                spec["sub"] is not None
                and not pos
                and cmd not in ("systemctl", "coredumpctl", "ip")
                and not help_requested
            ):
            return f"{cmd}: subcommand required ({', '.join(sorted(spec['sub']))})"
        if spec["deny"] and any(a in spec["deny"] for a in pos[1:]):
            return f"{cmd}: mutating verb not allowed"
    if any(denied(a) for a in pos):
        return "argument is on the deny list"
    return None

def run_readonly(command: str, grep: str | None = None, tail: int = 150) -> str:
    """Run ONE whitelisted read-only command (no pipes/shell). Filter output with `grep`, keep last `tail` lines."""
    if re.search(r"[|;&<>`\n]|\$\(", command):
        return "No pipes, redirects or shell syntax. Run one command and use the `grep` argument to filter."
    try:
        argv = shlex.split(command)
    except ValueError as e:
        return f"Parse error: {e}"
    if not argv:
        return "Empty command."
    cmd, args = argv[0], argv[1:]
    if cmd not in RO:
        return f"'{cmd}' is not allowed. Allowed: {', '.join(sorted(RO))}"
    if (err := validate(cmd, args)):
        return f"Refused: {err}"
    if "--help" not in args:
        if cmd in ("journalctl", "systemctl", "coredumpctl", "resolvectl") and "--no-pager" not in args:
            args.append("--no-pager")
        if cmd == "journalctl" and not any(
            a in ("-n", "--lines") or a.startswith("--lines=")
            for a in args
        ):
            args += ["-n", "300"]
    if cmd == "journalctl" and not any(a in ("-n", "--lines") or a.startswith("--lines=") for a in args):
        args += ["-n", "300"]
    env = {**os.environ, "PAGER": "cat", "SYSTEMD_PAGER": "cat", "GIT_PAGER": "cat", "GIT_OPTIONAL_LOCKS": "0"}
    if cmd == "radeontop":
        if "--" in args:
            return "radeontop: '--' is not allowed"
        args = ["-d", "-", *args]
    try:
        r = subprocess.run([cmd, *args], capture_output=True, text=True, timeout=20, env=env,
                           stdin=subprocess.DEVNULL, errors="replace")
    except FileNotFoundError:
        return f"{cmd}: not installed"
    except subprocess.TimeoutExpired:
        return f"{cmd}: timed out after 20s"
    out = r.stdout + (("\n" + r.stderr) if r.returncode else "")
    lines = out.splitlines()
    if grep:
        try:
            rx = re.compile(grep, re.I)
        except re.error as e:
            return f"Bad grep regex: {e}"
        lines = [l for l in lines if rx.search(l)]
    lines = [l[:300] for l in lines[-max(1, int(tail)):]]
    res = "\n".join(lines) or "(no output)"
    return res + (f"\n[exit {r.returncode}]" if r.returncode else "")

