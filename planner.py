import json
from typing import List, Optional

from llm import planner_llm


DEFAULT_WORKFLOW_STEPS = [
    "Discover test framework via detect_test_command",
    "Run test suite via run_command and capture failures",
    "Locate failing symbols and source files via search_text and read_file",
    "Generate and apply minimal patch via coder_llm",
    "Re-run tests to confirm green suite before PR review",
]


def plan_tasks(goal: str, repo_files: Optional[List[str]] = None) -> List[str]:
    """Use the fast 0.5B planner_llm to decompose a coding goal into ordered steps."""
    context = ""
    if repo_files:
        preview = ", ".join(repo_files[:30])
        context = f"\nRepository files (sample): {preview}"

    messages = [
        {
            "role": "system",
            "content": (
                "You are a fast Planner Agent. Decompose the coding goal into 4-6 concise, "
                "sequential execution steps using tools: detect_test_command, search_text, "
                "read_file, run_command, write_file. Reply ONLY with a JSON array of strings."
            ),
        },
        {"role": "user", "content": f"Goal: {goal}{context}"},
    ]

    try:
        resp = planner_llm(messages, tools=None, max_tokens=256)
        raw = (resp.choices[0].message.content or "").strip()
        start, end = raw.find("["), raw.rfind("]")
        if start != -1 and end > start:
            steps = json.loads(raw[start : end + 1])
            cleaned = [str(s).strip() for s in steps if str(s).strip()]
            if cleaned:
                return cleaned[:8]
    except Exception:
        pass

    return list(DEFAULT_WORKFLOW_STEPS)
