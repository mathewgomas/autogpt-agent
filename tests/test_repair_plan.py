"""Unit tests for M6.1 dependency-aware repair plan generation."""
from __future__ import annotations

import shutil
from pathlib import Path

from tools.repair_plan import build_repair_plan, format_repair_plan

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "fixtures"


def test_build_repair_plan_ranks_root_dependency_before_caller(tmp_path):
    ws = tmp_path / "multifile_2"
    shutil.copytree(FIXTURES_DIR / "multifile_2" / "files", ws)

    pytest_out = (
        "================ FAILURES ================\n"
        "FAILED test_billing.py::test_calculate_invoice_total\n"
        "test_billing.py:8: in test_calculate_invoice_total\n"
        "    assert calculate_invoice_total(200.0, 10.0, 0.05) == 189.0\n"
        "invoice.py:4: in calculate_invoice_total\n"
        "    discounted = apply_discount(price, discount_pct)\n"
        "pricing.py:3: in apply_discount\n"
        "E   assert 190.0 == 189.0\n"
    )

    plan = build_repair_plan(ws, pytest_out)
    assert plan["root_target"] == "pricing.py::apply_discount"
    assert plan["confidence"] == "High"
    assert plan["affected_callers"] == ["invoice.py::calculate_invoice_total"]
    assert plan["ranked_files"][0] == "pricing.py"
    assert plan["sequence"] == [
        "Fix pricing.py::apply_discount",
        "Re-run pytest",
        "Only modify invoice.py::calculate_invoice_total if failures remain",
    ]
    assert "assert 190.0 == 189.0" in plan["failing_assertions"]


def test_build_repair_plan_routes_sink_exceptions_to_upstream_caller(tmp_path):
    ws = tmp_path / "twohop"
    shutil.copytree(FIXTURES_DIR / "twohop" / "files", ws)

    pytest_out = (
        "================ FAILURES ================\n"
        "FAILED test_checkout_2hop.py::test_finalize_order_gold\n"
        "checkout.py:5: in finalize_order\n"
        "subtotal.py:4: in compute_tier_total\n"
        "rate_table.py:5: in lookup_tier_surcharge\n"
        "E   KeyError: 'Unknown tier code: gold'\n"
    )

    plan = build_repair_plan(ws, pytest_out)
    assert plan["root_target"] == "checkout.py::finalize_order"
    assert plan["confidence"] == "High"


def test_format_repair_plan_renders_readable_summary(tmp_path):
    ws = tmp_path / "multifile_2"
    shutil.copytree(FIXTURES_DIR / "multifile_2" / "files", ws)

    pytest_out = (
        "invoice.py:4: in calculate_invoice_total\n"
        "pricing.py:3: in apply_discount\n"
        "E   assert 190.0 == 180.0\n"
    )
    plan = build_repair_plan(ws, pytest_out)
    rendered = format_repair_plan(plan)

    assert "Repair Plan" in rendered
    assert "Likely root target: pricing.py::apply_discount" in rendered
    assert "Confidence: High" in rendered
    assert "Affected callers: invoice.py::calculate_invoice_total" in rendered
