import json
import shlex
import subprocess
import sys
from textwrap import dedent

import pytest


ANALYSIS = """\
from dylin.analyses.base_analysis import BaseDyLinAnalysis


class EvidenceAnalysis(BaseDyLinAnalysis):
    analysis_name = "EvidenceAnalysis"

    def write(self, dyn_ast, iid, old_vals, new_val):
        if type(new_val) is int and new_val == 42:
            self.add_finding(iid, dyn_ast, "Evidence")
"""

PROJECT_FUNCTIONS = """\
def trigger(value, depth):
    if depth:
        trigger(value, depth - 1)
    else:
        result = value


def entry(limit, /, *extras, scale=1, **settings):
    trigger(limit * scale, 30)
"""


@pytest.fixture
def run_analysis(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    output = tmp_path / "output"
    analysis = tmp_path / "evidence_analysis.py"
    analysis.write_text(ANALYSIS, encoding="utf-8")

    def run(filename, source, command, *, evidence=True):
        (project / filename).write_text(source, encoding="utf-8")
        args = [
            sys.executable, "-m", "dylin.cli", "--direct",
            "--project-root", str(project), "--output-dir", str(output),
            "--analysis", str(analysis),
        ]
        if evidence:
            args.append("--evidence")
        result = subprocess.run(
            [*args, "--", shlex.quote(sys.executable), *command],
            capture_output=True, text=True, timeout=60,
        )
        report = output / "output.json"
        if result.returncode or not report.is_file():
            logs = "\n".join(f"{path.name}\n{path.read_text()}" for path in sorted(output.glob("*.log")))
            pytest.fail(f"DyLin did not produce a report.\n{result.stdout}\n{result.stderr}\n{logs}")

        reports = json.loads(report.read_text(encoding="utf-8"))
        entry, = reports[0]["results"]["EvidenceAnalysis"]["results"]["Evidence"]
        return entry["finding"]

    return run


def test_main_script_evidence(tmp_path, run_analysis):
    finding = run_analysis("main.py", "result = 42\n", ["main.py"])
    assert finding["evidence"] == str(tmp_path / "project" / "main.py")


def test_outermost_function_evidence(tmp_path, run_analysis):
    # The recursive helper puts the entry function beyond the printed stack trace.
    source = PROJECT_FUNCTIONS + "\nentry(21, 'extra', scale=2, active=True)\n"
    finding = run_analysis("main.py", source, ["main.py"])
    assert finding["evidence"] == {
        "function": "entry",
        "path": str(tmp_path / "project" / "main.py"),
        "arguments": {
            "limit": "21",
            "extras": "('extra',)",
            "scale": "2",
            "settings": "{'active': True}",
        },
    }


def test_pytest_evidence(run_analysis):
    source = "import pytest\n\n" + PROJECT_FUNCTIONS + dedent("""
        @pytest.mark.parametrize("limit", [42], ids=["large"])
        def test_entry(limit):
            entry(limit)
    """)
    finding = run_analysis("test_entry.py", source, ["-m", "pytest", "-q", "test_entry.py"])
    assert finding["evidence"] == "test_entry.py::test_entry[large]"


def test_unittest_evidence(run_analysis):
    source = "import unittest\n\n" + PROJECT_FUNCTIONS + dedent("""
        class EvidenceTest(unittest.TestCase):
            def test_entry(self):
                entry(42)
    """)
    finding = run_analysis("test_entry.py", source, ["-m", "unittest", "test_entry"])
    assert finding["evidence"] == "test_entry.EvidenceTest.test_entry"


def test_evidence_disabled(run_analysis):
    finding = run_analysis("main.py", "result = 42\n", ["main.py"], evidence=False)
    assert "evidence" not in finding
