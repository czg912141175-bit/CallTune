"""Reproduce D.4 from the project root: python scripts/itops/accept_release_loghub.py"""
import hashlib
import json
import runpy
from pathlib import Path
from tempfile import NamedTemporaryFile

from execution_orchestrator import ExecutionOrchestrator
from policy_engine import PolicyEngine
from release_loghub_backend import DATA_SCOPE, RELEASE, ROOT, SOURCES, ReleaseLogHubBackend
from tool_runtime import ToolRuntime


REPORT = ROOT / "reports/itops_v1/d4_release_consumption.json"


class CheckFailed(ValueError):
    """Only static check names and trusted source names may appear in the report."""


def require(condition, name):
    if not condition:
        raise CheckFailed(name)


def checked_call(chain, tool, source, digest, **params):
    raw = json.dumps({"name": tool, "arguments": {"source": source, **params}})
    response = chain.process(raw)
    require(response["status"] == "release_execution_completed" and
            response["executed"] and response["release_backend_invoked"] and
            response["real_tool_executed"] and not response["synthetic_backend_invoked"] and
            not response["network_accessed"] and not response["ticket_operation_executed"],
            f"{source}/{tool}/execution")
    payload = response["result"]
    require(payload["sha256"] == digest and payload["source_dataset"] == source and
            payload["data_scope"] == DATA_SCOPE and payload["synthetic"] is False,
            f"{source}/{tool}/provenance")
    return payload["result"]


def consume(chain, source):
    data = (RELEASE / f"{source}.jsonl").read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    rows = [json.loads(line) for line in data.splitlines()]
    for row in rows:
        result = checked_call(chain, "get_log_event", source, digest, line_id=row["line_id"])
        require(result["found"] and result["record"] == row, f"{source}/record_equality")
        require("messages" not in row and row["anomaly_label"] is None and
                row["root_cause"] is None, f"{source}/unlabelled_log")

    event = rows[0]["event_id"]
    hits = checked_call(chain, "search_logs", source, digest, query=event, event_id=event)
    expected = [row for row in rows if row["event_id"] == event][:20]
    require(hits["records"] == expected and hits["count"] == len(expected),
            f"{source}/template_search")
    return {"sha256": digest, "records_retrieved_and_compared": len(rows),
            "template_search": {"event_id": event, "limit": 20,
                                "matched_line_ids": [r["line_id"] for r in expected]}}


def review_sft():
    # Load the existing pure contract audit without running the dataset builder.
    contract = runpy.run_path(str(ROOT / "26_build_sft_pilot_v1_2.py"))
    splits = {}
    for version in ("v0", "v1_1", "v1_2"):
        for split in ("train", "val"):
            path = Path("data") / f"sft_pilot_{version}" / f"{split}_messages.jsonl"
            data = (ROOT / path).read_bytes()
            records = [json.loads(line) for line in data.splitlines()]
            require(records and not contract["audit_records"](records, split),
                    f"sft/{version}/{split}/contract")
            splits[path.as_posix()] = {"samples": len(records),
                                       "sha256": hashlib.sha256(data).hexdigest()}
    return {"splits": splits, "message_roles": ["system", "user", "assistant"],
            "assistant_json_keys": sorted(contract["EXPECTED_KEYS"]),
            "actions": ["call", "clarify", "no_tool"],
            "v3_training_script": "29_train_qlora_pilot_v3.py",
            "v3_loss_targets": "assistant answer and end token; prompt masked",
            "loghub_use": "Unlabelled runtime evidence for read-only tool calls",
            "loghub_sft_samples_created": 0}


def main():
    report = {"stage": "D.4", "command": "python scripts/itops/accept_release_loghub.py",
              "source_directory": RELEASE.relative_to(ROOT).as_posix(), "datasets": {}}
    try:
        runtime = ToolRuntime(PolicyEngine(), principal_id="local_d4_acceptance")
        chain = ExecutionOrchestrator(runtime, runtime.parser, ReleaseLogHubBackend())
        for source in SOURCES:
            report["datasets"][source] = consume(chain, source)
        report["records_compared"] = sum(
            d["records_retrieved_and_compared"] for d in report["datasets"].values()
        )
        require(report["records_compared"] == 8000, "release/total_count")
        report["sft_contract"] = review_sft()
        report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAIL", error_type=type(exc).__name__)
        if isinstance(exc, CheckFailed):
            report["failed_check"] = str(exc)
    with NamedTemporaryFile(dir=REPORT.parent, delete=False) as output:
        output.write((json.dumps(report, indent=2) + "\n").encode("utf-8"))
    Path(output.name).replace(REPORT)
    print(report["status"], REPORT.relative_to(ROOT))
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
