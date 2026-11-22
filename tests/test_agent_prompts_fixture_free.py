import ast
import re
from pathlib import Path

TOKENS = re.compile(r"\b(gold|silver|TIER_RATES|lookup_tier_surcharge|compute_tier_total)\b", re.I)


def test_agent_source_names_no_benchmark_fixture_values():
    src = (Path(__file__).resolve().parents[1] / "agent.py").read_text()
    offenders = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and TOKENS.search(node.value):
            offenders.append((node.lineno, node.value[:70]))
    for i, line in enumerate(src.splitlines(), 1):
        if line.lstrip().startswith("#") and TOKENS.search(line):
            offenders.append((i, line.strip()[:70]))
    assert not offenders, offenders
