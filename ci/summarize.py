"""Turn the pytest JUnit report into results/summary.md for the run page and README."""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

report = Path(sys.argv[1] if len(sys.argv) > 1 else "results/junit.xml")
root = ET.parse(report).getroot()
suites = [root] if root.tag == "testsuite" else list(root)
rows, passed, failed, skipped = [], 0, 0, 0
for suite in suites:
    for case in suite.iter("testcase"):
        name = case.get("name")
        module = case.get("classname", "").split(".")[-1].replace("test_", "")
        if case.find("failure") is not None or case.find("error") is not None:
            state, failed = "failed", failed + 1
        elif case.find("skipped") is not None:
            state, skipped = "skipped", skipped + 1
        else:
            state, passed = "passed", passed + 1
        rows.append(f"| {module} | `{name}` | {state} |")

out = [f"**{passed} passed, {failed} failed, {skipped} skipped.** "
       "These tests need no API key: they check the agent graphs, tools, API routes and report.",
       "", "| Area | Test | Result |", "|---|---|---|", *rows, ""]
Path("results/summary.md").write_text("\n".join(out))
print("\n".join(out))
