import inspect
import logging
import os
from typing import Any, Dict, Optional
import sys
import json
import csv
import uuid
from pathlib import Path
from types import FrameType
from dynapyt.analyses.BaseAnalysis import BaseAnalysis
from dynapyt.instrument.IIDs import Location
import traceback
from filelock import FileLock


def _test_name_from_stack() -> Optional[str]:
    """Find the active test even when its runner is outside the reported trace."""
    frame: Optional[FrameType] = sys._getframe(1)
    unittest_case = None
    while frame is not None:
        module = frame.f_globals.get("__name__")
        function = frame.f_code.co_name
        if module == "_pytest.runner" and function == "runtestprotocol":
            return frame.f_locals["item"].nodeid
        if module == "unittest.case" and function == "run" and unittest_case is None:
            unittest_case = frame.f_locals["self"]
        frame = frame.f_back

    return unittest_case.id() if unittest_case is not None else None


def _project_entry_from_stack(project_root: Path) -> str | Dict[str, Any] | None:
    frame: Optional[FrameType] = sys._getframe(1)
    project_frame = None
    project_path = None
    main_path = None
    while frame is not None:
        code = frame.f_code
        if not code.co_filename.startswith("<"):
            path = Path(os.path.abspath(code.co_filename))
            if path.is_relative_to(project_root):
                if code.co_flags & inspect.CO_OPTIMIZED:
                    project_frame = frame
                    project_path = path
                elif code.co_name == "<module>" and frame.f_globals.get("__name__") == "__main__":
                    main_path = str(path)
        frame = frame.f_back

    if project_frame is None:
        return main_path

    names, varargs, kwargs, values = inspect.getargvalues(project_frame)
    names.extend(name for name in (varargs, kwargs) if name is not None)
    arguments = {}
    for name in names:
        if name not in values:
            arguments[name] = "<unavailable>"
            continue
        try:
            arguments[name] = repr(values[name])
        except Exception:
            arguments[name] = "<unrepresentable>"

    code = project_frame.f_code
    return {
        "function": getattr(code, "co_qualname", code.co_name),
        "path": str(project_path),
        "arguments": arguments,
    }


class BaseDyLinAnalysis(BaseAnalysis):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.unique_id = str(uuid.uuid4())
        self.unique_findings = set()
        self.findings = {}
        self.number_findings = 0
        self.meta = {}
        self.stack_levels = 20
        self.path = Path(self.output_dir)
        self.path.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(stream=sys.stderr)
        self.log = logging.getLogger("TestsuiteWrapper")
        self.log.setLevel(logging.DEBUG)

    def setup(self):
        # Hook for subclasses
        pass

    def add_finding(
        self,
        iid: int,
        filename: str,
        name: Optional[str] = "placeholder name",
        msg: Optional[str] = None,
    ) -> None:
        finding_key = (iid, filename, name)
        if finding_key in self.unique_findings:
            return
        self.unique_findings.add(finding_key)
        self.number_findings += 1
        stacktrace = "".join(traceback.format_stack(limit=self.stack_levels))
        location = self.iid_to_location(filename, iid)
        finding = self._create_error_msg(iid, location, stacktrace, msg)
        if os.environ.get("DYLIN_EVIDENCE") == "1":
            evidence = _test_name_from_stack()
            project_root = os.environ.get("DYLIN_PROJECT_ROOT")
            finding["evidence"] = (
                _project_entry_from_stack(Path(project_root)) if evidence is None and project_root else evidence
            )
        self.findings.setdefault(name, []).append(finding)

    def get_result(self) -> Any:
        findings = self._format_issues(self.findings)
        if len(findings) == 0:
            return None
        return {
            self.analysis_name: {
                "nmb_findings": self.number_findings,
                "is_sane": self.is_sane(),
                "meta": self.meta,
                "results": findings,
            }
        }

    """
    sanity check to make sure all findings are added properly
    """

    def is_sane(self) -> bool:
        return self.number_findings == sum(len(v) for v in self.findings.values())

    def add_meta(self, meta: any):
        self.meta = meta

    def _create_error_msg(
        self,
        iid: int,
        location: Location,
        stacktrace: Optional[str] = None,
        msg: Optional[str] = None,
    ) -> Any:
        return {
            "msg": msg,
            "trace": stacktrace,
            "location": location._asdict(),
            "uid": str(location),
            "iid": iid,
            "test_id": os.environ.get("PYTEST_CURRENT_TEST"),
        }

    def _format_issues(self, findings: Dict) -> Dict:
        res = {}
        for name in findings:
            found_iids = {}
            for finding in findings[name]:
                if not finding["uid"] in found_iids:
                    found_iids[finding["uid"]] = {"finding": finding, "n": 1}
                else:
                    found_iids[finding["uid"]]["n"] += 1
            res[name] = list(found_iids.values())
        return res

    def _write_detailed_results(self):
        temp_res = self.get_result()
        if temp_res is not None:
            result = {"meta": self.meta, "results": temp_res}
            filename = f"output-{str(self.analysis_name)}-{self.unique_id}-report.json"
            with open(self.path / filename, "w") as report:
                json.dump(result, report, indent=2)

    def _write_overview(self):
        # prevent reporting findings multiple times to the same iid
        results = self._format_issues(self.findings)
        row_findings = sum(len(results[f_name]) for f_name in results)
        csv_file = self.path / "findings.csv"
        with FileLock(str(csv_file) + ".lock"):
            rows_dict = {}
            if csv_file.exists():
                with open(csv_file, "r") as f:
                    for row in csv.reader(f):
                        if row:
                            rows_dict[row[0]] = int(row[1])
            rows_dict[self.analysis_name] = rows_dict.get(self.analysis_name, 0) + row_findings
            with open(csv_file, "w") as f:
                writer = csv.writer(f)
                writer.writerows([[k, v] for k, v in rows_dict.items()])

    def end_execution(self) -> None:
        self._write_detailed_results()
        self._write_overview()
