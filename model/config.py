import os
from pathlib import Path
import logging

NUM_CTX = int(os.environ.get("ASK_NUM_CTX", "65536"))
STDIN_INLINE_MAX = 6000    # bigger piped input is saved to a file, not inlined
HIST_BUDGET_TOK = NUM_CTX // 3   # share of the window that session memory may use
STATE = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "ask"
MAX_STEPS = 8
CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "ask"
SESS_DIR = STATE / "sessions"

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
MODEL = os.environ.get("ASK_MODEL", "qwen3-coder:30b")
KEEP_ALIVE = "30m"

STATE.mkdir(parents=True, exist_ok=True)

# Configure once at startup
logging.basicConfig(
    filename="app.log",
    filemode="a",  # "a" to append (default), "w" to overwrite on each run
    encoding="utf-8",
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

logger = logging.getLogger(__name__)




MAX_WIDTH = int(os.environ.get("ASK_WIDTH", "100"))

with open("system.md", "r") as f:
    SYSTEM = f.read()
