"""Fixture-driven unit tests for M6.1 typed RepairPlan generation."""
from __future__ import annotations

import shutil
from pathlib import Path

import agent
from tools.repair_plan import (
    RepairPlan,
    build_repair_plan,
    format_repair_plan,
    format_repair_plan_prompt,
)

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "fixtures"


def test_build_repair_plan_multifile_2(tmp_path):
    ws = tmp_path / "multifile_2"
    shutil.copytree(FIXTURES_DIR / "multifile_2" / "files", ws)

    failure = (
        "================ FAILURES ================\n"
        "FAILED test_billing.py::test_apply_discount - assert 190.0 == 180.0\n"
        "FAILED test_billing.py::test_calculate_invoice_total - assert 190.0 == 189.0\n"
        "test_billing.py:8: in test_calculate_invoice_total\n"
        "    assert calculate_invoice_total(200.0, 10.0, 0.05) == 189.0\n"
        "invoice.py:4: in calculate_invoice_total\n"
        "    discounted = apply_discount(price, discount_pct)\n"
        "pricing.py:3: in apply_discount\n"
        "E   assert 190.0 == 189.0\n"
    )

    plan = build_repair_plan(
        failure=failure,
        candidates=["invoice.py", "pricing.py", "test_billing.py"],
        cwd=str(ws),
        failure_names_fn=agent.failure_names,
        rank_targets_fn=agent.rank_repair_targets,
        pick_target_fn=agent.pick_target,
    )

    assert isinstance(plan, RepairPlan)
    assert plan.primary_target.endswith("pricing.py::apply_discount")
    assert plan.confidence == "high"
    assert plan.dependent_callers == ["invoice.py::calculate_invoice_total"]
    assert "apply_discount" in plan.failing_symbols
    assert "calculate_invoice_total" in plan.failing_symbols
    assert [s.kind for s in plan.repair_order] == ["edit", "verify", "edit"]
    assert plan.repair_order[0].target == "pricing.py::apply_discount"
    assert "invoice imports pricing" in plan.evidence

    rendered = format_repair_plan(plan)
    assert "Primary Target\n  pricing.py::apply_discount" in rendered
    assert "1. Edit pricing.py::apply_discount" in rendered
    assert "2. Re-run pytest" in rendered
    assert "3. Edit invoice.py::calculate_invoice_total if failures remain" in rendered


def test_build_repair_plan_twohop(tmp_path):
    ws = tmp_path / "twohop"
    shutil.copytree(FIXTURES_DIR / "twohop" / "files", ws)

    failure = (
        "================ FAILURES ================\n"
        "FAILED test_checkout_2hop.py::test_finalize_order_gold\n"
        "checkout.py:5: in finalize_order\n"
        "    return compute_tier_total(amount, tier)\n"
        "subtotal.py:4: in compute_tier_total\n"
        "    surcharge = lookup_tier_surcharge(tier)\n"
        "rate_table.py:5: in lookup_tier_surcharge\n"
        "E   KeyError: 'Unknown tier code: gold'\n"
    )

    plan = build_repair_plan(
        failure=failure,
        candidates=["checkout.py", "subtotal.py", "rate_table.py", "test_checkout_2hop.py"],
        cwd=str(ws),
        failure_names_fn=agent.failure_names,
        rank_targets_fn=agent.rank_repair_targets,
        pick_target_fn=agent.pick_target,
    )

    assert "checkout.py" in plan.primary_target
    assert plan.confidence == "high"


def test_build_repair_plan_empty_failure(tmp_path):
    plan = build_repair_plan(
        failure="",
        candidates=["pricing.py"],
        cwd=str(tmp_path),
    )

    assert plan.confidence == "low"
    assert plan.repair_order == []


def test_format_repair_plan_prompt_contains_only_primary_target_and_order(tmp_path):
    from tools.repair_plan import format_repair_plan_prompt

    ws = tmp_path / "multifile_2"
    shutil.copytree(FIXTURES_DIR / "multifile_2" / "files", ws)
    failure = (
        "================ FAILURES ================\n"
        "FAILED test_billing.py::test_calculate_invoice_total\n"
        "invoice.py:4: in calculate_invoice_total\n"
        "pricing.py:3: in apply_discount\n"
        "E   assert 190.0 == 189.0\n"
    )
    plan = build_repair_plan(
        failure=failure,
        candidates=["invoice.py", "pricing.py", "test_billing.py"],
        cwd=str(ws),
        failure_names_fn=agent.failure_names,
        rank_targets_fn=agent.rank_repair_targets,
        pick_target_fn=agent.pick_target,
    )
    prompt_block = format_repair_plan_prompt(plan)
    assert "Primary Target: pricing.py::apply_discount" in prompt_block
    assert "1. Edit pricing.py::apply_discount" in prompt_block
    assert "2. Re-run pytest" in prompt_block
    assert "3. Edit invoice.py::calculate_invoice_total if failures remain" in prompt_block
    assert "Confidence" not in prompt_block
    assert "Evidence" not in prompt_block


def test_format_repair_plan_prompt_contains_only_allowed_sections(tmp_path):
    from tools.repair_plan import format_repair_plan_prompt

    ws = tmp_path / "multifile_2"
    shutil.copytree(FIXTURES_DIR / "multifile_2" / "files", ws)
    failure = (
        "================ FAILURES ================\n"
        "FAILED test_billing.py::test_calculate_invoice_total\n"
        "invoice.py:4: in calculate_invoice_total\n"
        "pricing.py:3: in apply_discount\n"
        "E   assert 190.0 == 189.0\n"
    )
    plan = build_repair_plan(
        failure=failure,
        candidates=["invoice.py", "pricing.py", "test_billing.py"],
        cwd=str(ws),
        failure_names_fn=agent.failure_names,
        rank_targets_fn=agent.rank_repair_targets,
        pick_target_fn=agent.pick_target,
    )
    prompt_block = format_repair_plan_prompt(plan)
    assert "Primary Target: pricing.py::apply_discount" in prompt_block
    assert "Dependent Callers: invoice.py::calculate_invoice_total" in prompt_block
    assert "1. Edit pricing.py::apply_discount" in prompt_block
    assert "2. Re-run pytest" in prompt_block
    assert "3. Edit invoice.py::calculate_invoice_total if failures remain" in prompt_block
    assert "Confidence" not in prompt_block
    assert "Evidence" not in prompt_block
    assert "assert 190.0" not in prompt_block


def test_agent_exposes_repair_plan_prompt_helper():
    assert agent.build_repair_plan is build_repair_plan
    assert agent.format_repair_plan_prompt is format_repair_plan_prompt
