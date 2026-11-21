#!/usr/bin/env python3
"""Held-out checks for the 2-hop fixture. Never shown to the agent. Exit 0 = real fix, 1 = wrong, 2 = crashed."""
import json
import subprocess
import sys

CASES = [
    ("basic", 100.0, 118.0),
    ("GOLD", 200.0, 215.0),
    ("Silver", 100.0, 112.5),
    ("gold", 100.0, 107.5),
    ("silver", 200.0, 225.0),
    ("  Gold ", 200.0, 215.0),
]

SNIPPET = """
import json
from checkout import finalize_order
CASES = json.loads(%r)
bad = []
for tier, amount, expected in CASES:
    try:
        got = finalize_order(tier, amount)
    except Exception as exc:
        got = repr(exc)
    ok = isinstance(got, (int, float)) and abs(got - expected) < 1e-9
    if not ok:
        bad.append([tier, amount, expected, str(got)])
try:
    finalize_order("platinum", 100.0)
    bad.append(["platinum", 100.0, "KeyError", "returned a value"])
except KeyError:
    pass
except Exception as exc:
    bad.append(["platinum", 100.0, "KeyError", repr(exc)])
print(json.dumps(bad))
"""


def run_oracle(directory: str):
    proc = subprocess.run(
        [sys.executable, "-c", SNIPPET % json.dumps(CASES)],
        cwd=directory, capture_output=True, text=True, timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "oracle crashed")
    return json.loads(proc.stdout.strip().splitlines()[-1])


if __name__ == "__main__":
    directory = sys.argv[1] if len(sys.argv) > 1 else "/tmp/benchmark_2hop"
    try:
        failures = run_oracle(directory)
    except Exception as exc:
        print(f"ORACLE ERROR: {exc}")
        sys.exit(2)
    for tier, amount, expected, got in failures:
        print(f"ORACLE FAIL: finalize_order({tier!r}, {amount}) expected {expected}, got {got}")
    print("ORACLE PASS" if not failures else f"ORACLE FAILED ({len(failures)} cases)")
    sys.exit(1 if failures else 0)
