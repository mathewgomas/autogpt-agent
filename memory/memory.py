import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any

REPO_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = REPO_ROOT / "logs"
MEMORY_FILE = LOG_DIR / "memory.jsonl"


def save_memory(entry: str, metadata: Dict[str, Any] | None = None) -> None:
    """Appends a structured JSONL entry to the agent's root logs/memory.jsonl."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "entry": entry,
    }
    if metadata:
        record["metadata"] = metadata

    with MEMORY_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_recent_memories(limit: int = 10) -> List[Dict[str, Any]]:
    """Reads the most recent JSONL entries from logs/memory.jsonl."""
    if not MEMORY_FILE.exists():
        return []

    lines = MEMORY_FILE.read_text(encoding="utf-8").splitlines()
    entries = []
    for line in lines[-limit:]:
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return entries
