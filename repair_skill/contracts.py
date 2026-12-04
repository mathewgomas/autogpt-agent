from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

OUTCOME_CLASSES = ("PASS", "FAIL", "PROVIDER_ERROR", "TIMEOUT", "INVALID_ENV")
RepoType = Literal["auto", "local", "github"]


@dataclass(frozen=True)
class FailureReport:
    runner: str
    command: list[str]
    exit_code: int
    failing_files: list[str]
    failing_nodes: list[str]
    error_types: list[str]
    failure_signature_hash: str
    excerpt: str


@dataclass
class RepairRequest:
    repo: str
    head_sha: str
    repo_type: RepoType = "auto"
    pr_number: int | None = None
    test_cmd: str | None = None
    provider: str | None = None
    model: str = "qwen2.5-coder:1.5b"
    seed: int = 2
    timeout_s: int = 300
    enable_repo_graph: bool = True
    enable_state_model_template: bool = True
    enable_call_signature_guard: bool = True
    enable_repair_memory: bool = True
    enable_state_graph: bool = False
    output_dir: str = "results/github_repair"
    keep_workspace: bool = False
    execute: bool = False
    job_id: str | None = None


@dataclass
class RepairResult:
    job_id: str
    repo: str
    pr_number: int | None
    head_sha: str
    outcome: str
    invalid: bool
    utc_started_at: str
    utc_finished_at: str
    elapsed_s: float
    config_sha256: str
    diff_sha256: str | None
    trajectory_hash: str | None
    failure_report: dict[str, Any] | None
    telemetry: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    patch_file: str | None = None
