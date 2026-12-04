from __future__ import annotations

from repair_skill.build_prompt import build_single_line_task_prompt
from repair_skill.classify_failure import (
    classify_failure,
    compute_config_sha256,
    detect_test_command,
    sha256_text,
)
from repair_skill.contracts import (
    OUTCOME_CLASSES,
    FailureReport,
    RepairRequest,
    RepairResult,
)
from repair_skill.memory_lookup import lookup_repair_memory
from repair_skill.runner import clone_at_commit, parse_agent_forensics, run_repair
from repair_skill.verify_patch import get_workspace_diff, verify_workspace_patch

__all__ = [
    "OUTCOME_CLASSES",
    "FailureReport",
    "RepairRequest",
    "RepairResult",
    "build_single_line_task_prompt",
    "classify_failure",
    "clone_at_commit",
    "compute_config_sha256",
    "detect_test_command",
    "get_workspace_diff",
    "lookup_repair_memory",
    "parse_agent_forensics",
    "run_repair",
    "sha256_text",
    "verify_workspace_patch",
]
