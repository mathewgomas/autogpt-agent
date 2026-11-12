import json
import os
import re
import sys
from typing import Dict, Any, List
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt, Confirm
from rich.table import Table
from rich.syntax import Syntax
from openai import OpenAI

from config import LLM_BASE_URL, LLM_MODEL, LLM_API_KEY
from tools.registry import TOOL_DEFINITIONS, dispatch_tool
from tools.git_agent_tools import run_command, create_pull_request
from memory.memory import save_memory

console = Console()

client = OpenAI(
    base_url=LLM_BASE_URL,
    api_key=LLM_API_KEY,
    timeout=120,
    max_retries=1
)

SYSTEM_PROMPT = """You are an Autonomous GitHub Coding Agent.

Execution Rules:
1. When a user asks about code architecture or specific files:
   - You MUST call `read_file` on EVERY file mentioned by name in the prompt before responding.
   - If the request mentions `agent.py`, `config.py`, and `planner.py`, you must call `read_file` on all three files.
   - NEVER infer contents, guess directory locations, or summarize unread files.
2. For coding and bug-fix tasks:
   - Run tests with `run_command` (e.g., `pytest`).
   - Read failing tests and implementation files with `read_file`.
   - Apply surgical fixes with `patch_file` or `write_file`.
   - Re-run tests with `run_command` until passing with exit code 0.
3. Conclude with a factual summary grounded strictly in the files you actually read.
"""


def outline(text: str) -> str:
    """Keeps def/class/CONSTANT lines so small models see structure, not just imports."""
    keep = [l for l in text.splitlines() if re.match(r"\s*(def |class |[A-Z_]+ = )", l)]
    return "\n".join(keep)[:3000] or text[:3000]


def extract_mentioned_files(text: str) -> set:
    """Extracts explicit file paths mentioned in the user prompt."""
    matches = re.findall(r'\b[\w./-]+\.(?:py|ts|tsx|js|jsx|json|md|yml|yaml|sh)\b', text)
    return {os.path.normpath(m) for m in matches}


def prune_messages(messages: List[Dict[str, Any]], max_tool_history: int = 8) -> List[Dict[str, Any]]:
    """Keeps system prompt, user goal, and compresses older tool calls to prevent context overflow."""
    if len(messages) <= max_tool_history + 2:
        return messages

    system_msg = messages[0]
    goal_msg = messages[1]
    tail_messages = messages[-max_tool_history:]

    return [
        system_msg,
        goal_msg,
        {"role": "system", "content": "[Context pruned: Prior inspection steps compressed to maintain focus]"}
    ] + tail_messages


def detect_test_success(command: str, result: Dict[str, Any]) -> bool:
    """Analyzes whether a run_command execution represents a successful test run."""
    test_keywords = ["pytest", "vitest", "pnpm test", "npm test", "jest", "python -m unittest", "cargo test"]
    is_test_cmd = any(keyword in command.lower() for keyword in test_keywords)
    return is_test_cmd and isinstance(result, dict) and result.get("exit_code") == 0


def get_git_status(target_dir: str = ".") -> Dict[str, Any]:
    """Gathers local repository status to determine current branch and modified files."""
    branch_res = run_command("git rev-parse --abbrev-ref HEAD", cwd=target_dir)
    status_res = run_command("git status --porcelain", cwd=target_dir)
    repo_url_res = run_command("git config --get remote.origin.url", cwd=target_dir)

    branch = branch_res["stdout"].strip() if branch_res["exit_code"] == 0 else "main"
    modified_files = [line.strip() for line in status_res["stdout"].splitlines() if line.strip()]
    origin_url = repo_url_res["stdout"].strip() if repo_url_res["exit_code"] == 0 else ""

    repo_slug = ""
    if "github.com" in origin_url:
        cleaned = origin_url.replace("git@github.com:", "").replace("https://github.com/", "")
        repo_slug = cleaned.replace(".git", "")

    return {
        "branch": branch,
        "modified_files": modified_files,
        "repo_slug": repo_slug
    }


def handle_pull_request_flow(user_goal: str, execution_summary: str, target_cwd: str = "."):
    """Interactive confirmation gate to prepare branch, commit files, push, and open PR."""
    console.print("\n")
    console.print(Panel(
        "[bold green]✔ Verification Successful: All relevant test suites passed.[/bold green]\n"
        "The workspace contains verified code modifications ready for GitHub submission.",
        title="[bold cyan]Automated QA Checkpoint[/bold cyan]",
        border_style="green"
    ))

    git_info = get_git_status(target_cwd)
    repo_guess = git_info["repo_slug"]
    has_changes = len(git_info["modified_files"]) > 0

    if not has_changes:
        console.print("[yellow]Notice: No modified or untracked files detected in repository status. Skipping PR creation.[/yellow]")
        return

    diff_res = run_command("git diff", cwd=target_cwd)
    if diff_res["exit_code"] == 0 and diff_res["stdout"].strip():
        console.print("\n[bold cyan]── Proposed Git Diff ──[/bold cyan]")
        console.print(Syntax(diff_res["stdout"], "diff", theme="monokai", line_numbers=True))

    table = Table(title="Pending Repository Changes", border_style="cyan")
    table.add_column("Status Flag", style="magenta")
    table.add_column("File Path", style="white")
    for change in git_info["modified_files"]:
        parts = change.split(maxsplit=1)
        flag = parts[0] if len(parts) > 1 else "?"
        fname = parts[1] if len(parts) > 1 else change
        table.add_row(flag, fname)
    console.print(table)

    should_pr = Confirm.ask(
        "[bold yellow]Do you want to push these changes and create a Pull Request on GitHub?[/bold yellow]",
        default=True
    )

    if not should_pr:
        console.print("[blue]PR creation skipped by user. Local modifications remain staged in your workspace.[/blue]")
        return

    repo_name = Prompt.ask(
        "Enter target GitHub repository ([italic]owner/repo[/italic])",
        default=repo_guess or "mathewgomas/matrix-ready-build-system"
    )

    default_branch_name = f"fix/{user_goal.lower().replace(' ', '-')[:30]}"
    target_branch = Prompt.ask("Enter branch name for this PR", default=default_branch_name)
    base_branch = Prompt.ask("Enter base branch", default="main")
    pr_title = Prompt.ask("Enter Pull Request Title", default=f"fix: resolve {user_goal[:50]}")

    pr_body = (
        f"## Summary of Changes\n\n"
        f"Autonomous fix generated by AutoGPT Coding Agent for task:\n"
        f"> **{user_goal}**\n\n"
        f"### Verification\n"
        f"- Unit/Integration test suites re-executed and verified green locally.\n\n"
        f"### Detailed Execution Notes\n"
        f"{execution_summary[:800]}\n"
    )

    console.print(f"\n[cyan]Switching to branch '{target_branch}' and committing changes...[/cyan]")
    run_command(f"git checkout -B {target_branch}", cwd=target_cwd)
    run_command("git add -A", cwd=target_cwd)
    commit_res = run_command(f'git commit -m "{pr_title}"', cwd=target_cwd)

    if commit_res["exit_code"] != 0 and "nothing to commit" not in commit_res["stdout"]:
        console.print(f"[red]Commit failed:[/red] {commit_res['stderr']}")
        return

    console.print(f"[cyan]Pushing '{target_branch}' to origin...[/cyan]")
    push_res = run_command(f"git push -u origin {target_branch}", cwd=target_cwd)
    if push_res["exit_code"] != 0:
        console.print(f"[red]Failed to push branch to origin:[/red] {push_res['stderr']}")
        return

    console.print(f"[cyan]Opening Pull Request on GitHub against {repo_name} ({base_branch})...[/cyan]")
    pr_result = create_pull_request(
        repo_name=repo_name,
        branch_name=target_branch,
        title=pr_title,
        body=pr_body,
        base_branch=base_branch
    )

    if pr_result.get("status") == "created":
        console.print(Panel(
            f"[bold green]Pull Request Created Successfully![/bold green]\n\n"
            f"PR Number: [bold]{pr_result.get('pr_number')}[/bold]\n"
            f"URL: [link={pr_result.get('pr_url')}]{pr_result.get('pr_url')}[/link]",
            title="[bold green]GitHub Action Complete[/bold green]",
            border_style="green"
        ))
        save_memory(f"Created PR #{pr_result.get('pr_number')} for {repo_name}: {pr_result.get('pr_url')}")
    else:
        console.print(Panel(
            f"[bold red]Failed to open Pull Request[/bold red]\n\n"
            f"Details: {pr_result.get('error', 'Unknown error')}",
            title="[bold red]PR Error[/bold red]",
            border_style="red"
        ))


def run_coding_agent():
    console.print(Panel.fit(
        "[bold green]AutoGPT Autonomous GitHub Coding Agent[/bold green]\n"
        "[dim]Dynamic Tool Execution • Test-Driven Verification • PR Orchestration[/dim]",
        border_style="green"
    ))

    user_goal = console.input("[bold cyan]Enter Coding Task / Target Repo:[/] ")
    if not user_goal.strip():
        console.print("[red]Task description cannot be empty.[/red]")
        return

    target_working_dir = Prompt.ask("Enter working directory for this task", default=".")

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Working Directory: {target_working_dir}\nGoal: {user_goal}"}
    ]

    max_turns = 15
    turn = 0
    tests_verified = False
    files_read = set()
    file_texts = {}
    failed_reads = set()
    required_files = extract_mentioned_files(user_goal)
    last_summary = ""

    while turn < max_turns:
        turn += 1
        console.print(f"\n[bold yellow]── Turn {turn}/{max_turns} Reasoning & Planning... ──[/bold yellow]")

        try:
            response = client.chat.completions.create(
                model=LLM_MODEL,
                messages=messages,
                tools=TOOL_DEFINITIONS,
                tool_choice="auto",
                temperature=0.1,
                max_tokens=512
            )
        except Exception as e:
            console.print(f"[bold red]LLM Provider Error:[/bold red] {e}")
            break

        msg = response.choices[0].message
        messages.append(msg)
        messages = prune_messages(messages)

        if msg.content:
            console.print(Panel(msg.content, title="[dim]Agent Thoughts[/dim]", border_style="dim"))
            last_summary += "\n" + msg.content

        if not msg.tool_calls:
            missing_files = required_files - files_read
            if missing_files and turn < max_turns - 1:
                console.print(f"[bold yellow]⚠ Read Guard Triggered: Missing {sorted(missing_files)}. Forcing inspection...[/bold yellow]")
                messages.append({
                    "role": "user",
                    "content": (
                        f"STOP: You have only read {sorted(files_read)}. "
                        f"You MUST call read_file on the remaining requested files: {sorted(missing_files)} before summarizing."
                    )
                })
                continue

            console.print("[bold green]Agent completed execution pipeline.[/bold green]")
            break

        for _skipped in msg.tool_calls[5:]:
            messages.append({
                "role": "tool",
                "tool_call_id": _skipped.id,
                "content": "Skipped: too many tool calls in one turn. Make at most 5."
            })
        for tool_call in msg.tool_calls[:5]:
            fn_name = tool_call.function.name
            call_id = tool_call.id

            try:
                args = json.loads(tool_call.function.arguments)
            except Exception:
                args = {}

            if not isinstance(args, dict):
                args = {}
            args.pop("tool", None)
            if fn_name == "run_command" and "cwd" not in args:
                args["cwd"] = target_working_dir

            console.print(f"[bold cyan]Action:[/] [green]{fn_name}[/green]({json.dumps(args, indent=2)})")

            already_read = (
                fn_name == "read_file"
                and args.get("path")
                and os.path.normpath(str(args["path"])) in files_read
            )
            failed_before = (
                fn_name == "read_file"
                and args.get("path")
                and os.path.normpath(str(args["path"])) in failed_reads
            )
            if failed_before:
                result = f"{args['path']} does not exist. Do NOT retry it. Only read real files from list_dir."
            elif already_read:
                result = (
                    f"You already read {args['path']}. Do NOT read it again. "
                    "Read a different file, or answer in plain text now."
                )
            else:
                try:
                    result = dispatch_tool(fn_name, args)
                except Exception as e:
                    result = {"error": f"Dispatcher exception on {fn_name}: {str(e)}"}

            if fn_name == "read_file" and not already_read and isinstance(result, str) and not result.startswith("Error:"):
                if args.get("path"):
                    _key = os.path.normpath(str(args["path"]))
                    files_read.add(_key)
                    file_texts[_key] = outline(str(result))

            if (fn_name == "read_file" and not already_read and not failed_before
                    and isinstance(result, str) and result.startswith("Error:") and args.get("path")):
                failed_reads.add(os.path.normpath(str(args["path"])))

            if fn_name == "run_command":
                cmd = args.get("command", "")
                if detect_test_success(cmd, result):
                    tests_verified = True
                    console.print(f"[bold green]✓ Verified passing test suite:[/] [italic]{cmd}[/italic]")

            res_str = json.dumps(result) if isinstance(result, (dict, list)) else str(result)
            preview = res_str[:400] + ("..." if len(res_str) > 400 else "")
            console.print(f"[bold magenta]Result:[/] {preview}")

            save_memory(f"Task: {user_goal} | Action: {fn_name} | Result: {preview}")

            messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": res_str[:1500] + ("\n...[truncated]" if len(res_str) > 1500 else "")
            })

    if files_read and file_texts:
              
        console.print("\n[bold yellow]No summary produced. Requesting final summary...[/bold yellow]")
        material = "\n\n".join(f"=== {n} ===\n{t}" for n, t in file_texts.items())
        fresh = [
            {"role": "system", "content": "You are a code reviewer. Write a clear, factual summary."},
            {"role": "user", "content": (
                f"Task: {user_goal}\n\nFiles:\n{material}\n\n"
                "Write exactly one line per file, covering exactly these files: "
                + ", ".join(file_texts) + ".\n"
                "Example line: config.py: reads settings from environment variables.\n"
                "Do not copy code. Do not use code blocks."
            )},
        ]
        try:
            final = client.chat.completions.create(
                model=LLM_MODEL, messages=fresh, temperature=0.1, max_tokens=512
            )
            text = final.choices[0].message.content or ""
            if text:
                console.print(Panel(text, title="[bold green]Summary[/bold green]", border_style="green"))
                last_summary = text
        except Exception as e:
            console.print(f"[bold red]Summary request failed:[/bold red] {e}")

    if tests_verified:
        handle_pull_request_flow(
            user_goal=user_goal,
            execution_summary=last_summary,
            target_cwd=target_working_dir
        )
    else:
        console.print("\n[yellow]Task loop completed without explicit passing test confirmation. PR prompt bypassed.[/yellow]")


if __name__ == "__main__":
    run_coding_agent()
