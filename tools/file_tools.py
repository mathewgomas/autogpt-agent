from pathlib import Path

MAX_READ_BYTES = 100_000

def write_file(path: str, content: str) -> str:
    target = Path(path)
    if target.is_dir():
        return f"Error: {path} is a directory, not a file path."
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} characters to {path}"

def read_file(path: str) -> str:
    target = Path(path)
    if not target.exists():
        return f"Error: File {path} not found"
    if target.is_dir():
        return f"Error: {path} is a directory. Use list_dir to see its contents."
    data = target.read_bytes()
    truncated = len(data) > MAX_READ_BYTES
    text = data[:MAX_READ_BYTES].decode("utf-8", errors="replace")
    if truncated:
        text += f"\n...[truncated, file is {len(data)} bytes]"
    return text
