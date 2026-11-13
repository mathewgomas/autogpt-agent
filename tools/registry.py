import json
from pathlib import Path
from tools.file_tools import read_file, write_file
from tools.search_text import search_text
from tools.test_discovery import detect_test_command
from tools.repository_summary import repository_summary
from tools.git_agent_tools import run_command, clone_repo, create_pull_request
from tools.project_tools import tree_view
from tools.web_search import search

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "detect_test_command",
            "description": "Detects the test framework and returns the test command (e.g., pytest, pnpm vitest run, npm test).",
            "parameters": {
                "type": "object",
                "properties": {
                    "root": {"type": "string", "description": "Root directory to inspect (default '.')."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "repository_summary",
            "description": "Returns a clean list of source, test, and config files in the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "root": {"type": "string", "description": "Root directory to summarize (default '.')."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_text",
            "description": "Search for a text pattern across files in the repository and return matching file paths.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Text pattern to search for."},
                    "root": {"type": "string", "description": "Root directory to search (default '.')."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tree_view",
            "description": "Recursively displays the full file tree of the project. Use this to see all source file paths across tools/, memory/, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "root": {"type": "string", "description": "Root directory path (default is '.')."}
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "Lists immediate files and subdirectories at a path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path (use '.' for root)."}
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Reads the entire contents of a specific file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path to read."}
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Writes updated code to a file path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Target file path."},
                    "content": {"type": "string", "description": "Content to write."}
                },
                "required": ["path", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Runs a shell command in a directory. Use this to execute tests or inspect git status.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The shell command to execute."},
                    "cwd": {"type": "string", "description": "Directory to run command in."}
                },
                "required": ["command"]
            }
        }
    }
]

def list_dir(path: str = ".") -> dict:
    target = Path(path if path else ".")
    if not target.exists():
        return {"error": f"Path '{path}' does not exist"}
    if not target.is_dir():
        return {"error": f"Path '{path}' is not a directory"}
    entries = []
    for item in sorted(target.iterdir()):
        if item.name.startswith((".", "__pycache__", "node_modules", ".venv")):
            continue
        entries.append(f"{item.name}/" if item.is_dir() else item.name)
    return {"entries": entries}

def _dispatch_tool(tool_name: str, arguments: dict):
    if not isinstance(arguments, dict):
        return {"error": f"Arguments must be a dict, got {type(arguments).__name__}"}

    if tool_name == "tree_view":
        root = arguments.get("root") or "."
        return tree_view(str(root))

    elif tool_name == "list_dir":
        path = arguments.get("path") or "."
        return list_dir(str(path))

    elif tool_name == "read_file":
        path = arguments.get("path")
        if not path or not isinstance(path, str):
            return {"error": "Missing or invalid 'path' parameter. Must be a valid string path."}
        return read_file(path)

    elif tool_name == "write_file":
        path = arguments.get("path")
        content = arguments.get("content")
        if not path or not isinstance(path, str):
            return {"error": "Missing or invalid 'path' parameter."}
        if content is None:
            return {"error": "Missing 'content' parameter."}
        return write_file(path, str(content))

    elif tool_name == "run_command":
        cmd = arguments.get("command")
        if not cmd or not isinstance(cmd, str):
            return {"error": "Missing 'command' parameter."}
        cwd = arguments.get("cwd") or "."
        return run_command(cmd, str(cwd))

    elif tool_name == "search_text":
        pattern = arguments.get("pattern")
        if not pattern or not isinstance(pattern, str):
            return {"error": "Missing or invalid 'pattern' parameter."}
        root = str(arguments.get("root") or arguments.get("directory") or ".")
        return search_text(pattern, root=root)

    elif tool_name == "detect_test_command":
        root = str(arguments.get("root") or ".")
        cmd = detect_test_command(root=root)
        return {"test_command": cmd}

    elif tool_name == "repository_summary":
        root = str(arguments.get("root") or ".")
        return {"files": repository_summary(root=root)}

    return {"error": f"Unknown tool: {tool_name}"}


def dispatch_tool(tool_name, arguments):
    # Small models sometimes send arguments as a JSON string or as null
    if arguments is None:
        arguments = {}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            return {"error": "Arguments were not valid JSON. Send a JSON object with every required field filled in."}
    try:
        return _dispatch_tool(tool_name, arguments)
    except Exception as e:
        return {"error": f"{tool_name} failed: {type(e).__name__}: {e}"}
