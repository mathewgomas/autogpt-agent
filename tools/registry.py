import json
from pathlib import Path
from tools.file_tools import read_file, write_file, patch_file
from tools.search_text import search_text
from tools.test_discovery import detect_test_command
from tools.repository_summary import repository_summary
from tools.code_index import index_python_file
from tools.git_agent_tools import run_command, clone_repo, create_pull_request
from tools.project_tools import tree_view
from tools.web_search import search
from tools.git_workflow import git_branch, git_commit, git_diff, git_status

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "index_python_file",
            "description": "Extracts top-level classes, function signatures, uppercase constants, and imports from a Python file using AST.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the Python file to index."},
                },
                "required": ["path"],
            },
        },
    },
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
            "name": "patch_file",
            "description": "Replaces one exact, unique block of text in an existing file. Read the file first and provide the exact target block.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Target file path."},
                    "target_block": {"type": "string", "description": "Exact existing text to replace."},
                    "replacement_block": {"type": "string", "description": "Replacement text."}
                },
                "required": ["path", "target_block", "replacement_block"]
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
    },
    {
        "type": "function",
        "function": {
            "name": "git_status",
            "description": "Inspect current Git branch and working tree status in the target repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "cwd": {"type": "string", "description": "Target repository directory."},
                    "short": {"type": "boolean", "description": "Use short porcelain format (default true)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_diff",
            "description": "Show unified Git diff for unstaged or staged changes in the target repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "cwd": {"type": "string", "description": "Target repository directory."},
                    "path": {"type": "string", "description": "Optional relative file path filter."},
                    "staged": {"type": "boolean", "description": "Inspect staged changes (--staged) when true."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_branch",
            "description": "List branches or create/checkout a branch in the target repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "cwd": {"type": "string", "description": "Target repository directory."},
                    "name": {"type": "string", "description": "Branch name to create or switch to; omit to list branches."},
                    "checkout": {"type": "boolean", "description": "Checkout the branch immediately (default true)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_commit",
            "description": "Stage files and create a Git commit in the target repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "message": {"type": "string", "description": "Commit message."},
                    "cwd": {"type": "string", "description": "Target repository directory."},
                    "files": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Specific relative paths to stage; stages all when omitted and stage_all=true.",
                    },
                    "stage_all": {"type": "boolean", "description": "Stage all changes with git add -A (default true)."},
                },
                "required": ["message"],
            },
        },
    },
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

    elif tool_name == "patch_file":
        path = arguments.get("path")
        target_block = arguments.get("target_block")
        replacement_block = arguments.get("replacement_block")
        if not isinstance(path, str) or not path:
            return {"error": "Missing or invalid 'path' parameter."}
        if not isinstance(target_block, str) or not target_block:
            return {"error": "Missing or invalid 'target_block' parameter."}
        if not isinstance(replacement_block, str):
            return {"error": "Missing or invalid 'replacement_block' parameter."}
        return patch_file(path, target_block, replacement_block)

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

    elif tool_name == "index_python_file":
        path = str(arguments.get("path") or "")
        return index_python_file(path)

    elif tool_name == "git_status":
        return git_status(cwd=arguments.get("cwd"), short=bool(arguments.get("short", True)))

    elif tool_name == "git_diff":
        return git_diff(cwd=arguments.get("cwd"), path=arguments.get("path"), staged=bool(arguments.get("staged", False)))

    elif tool_name == "git_branch":
        return git_branch(cwd=arguments.get("cwd"), name=arguments.get("name"), checkout=bool(arguments.get("checkout", True)))

    elif tool_name == "git_commit":
        return git_commit(
            message=str(arguments.get("message") or ""),
            cwd=arguments.get("cwd"),
            files=arguments.get("files"),
            stage_all=bool(arguments.get("stage_all", True)),
        )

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
