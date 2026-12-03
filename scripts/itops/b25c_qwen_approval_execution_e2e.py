#!/usr/bin/env python3
"""B2.5C: local Qwen3 -> policy -> approval -> synthetic execution E2E."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ITOPS = ROOT / "scripts" / "itops"

for entry in (str(ROOT), str(ITOPS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)


# Reuse the already-validated local Qwen3 loading and generation functions.
import b25b_approval_e2e as model_harness

from policy_engine import PolicyEngine
from tool_runtime import ToolRuntime
from approval_ledger import ApprovalLedger
from approval_runtime_adapter import ApprovalRuntimeAdapter
from approval_service import ApprovalService
from execution_ledger import ExecutionLedger
from execution_runtime_adapter import ExecutionRuntimeAdapter


WORKER_ID = "local_test_worker"


def synthetic_create_ticket(arguments: dict, calls: list) -> dict:
    """A local callback only; it does not contact an ITSM system."""
    calls.append(dict(arguments))
    return {
        "simulated": True,
        "synthetic_ticket_id": f"SYNTHETIC-CALLTUNE-{len(calls):03d}",
        "operation": "create_ticket",
    }


def main() -> None:
    print("=" * 76)
    print("CALLTUNE STAGE 3D-B2.5C QWEN3 APPROVAL-EXECUTION E2E")
    print("=" * 76)

    config = model_harness.load_approval_config()
    requester_id = model_harness.REQUESTER_ID
    approver_ids = config.get("approver_ids")

    if not isinstance(approver_ids, list) or not approver_ids:
        raise RuntimeError("Configured approver allowlist is empty")
    approver_id = approver_ids[0]

    if requester_id == approver_id or requester_id in approver_ids:
        raise RuntimeError("Requester and approver must be independent identities")

    print("[PASS] Approval configuration loaded")
    print("Requester:", requester_id)
    print("Approver:", approver_id)

    model_path = model_harness.resolve_model_path()
    raw_output, device, resolved_model_path = (
        model_harness.generate_model_tool_call(model_path)
    )
    if not isinstance(raw_output, str):
        raise TypeError("Qwen3 helper did not return a string tool call")

    policy_engine = PolicyEngine()
    runtime = ToolRuntime(
        policy_engine=policy_engine,
        principal_id=requester_id,
    )

    parsed_call = runtime.parser.parse(raw_output)
    if parsed_call is None or parsed_call.name != "create_ticket":
        raise RuntimeError(
            "B2.5C expects the validated Qwen3 create_ticket tool call; "
            f"received {getattr(parsed_call, 'name', None)!r}"
        )

    print("[PASS] Local Qwen3 generated create_ticket")
    print("Device:", device)
    print("Model path:", resolved_model_path)

    executor_calls = []
    results = {
        "stage": "3D-B2.5C",
        "model": "Qwen3-1.7B",
        "device": device,
        "model_path": str(resolved_model_path),
        "requester_id": requester_id,
        "approver_id": approver_id,
        "worker_id": WORKER_ID,
        "model_output_sha256": hashlib.sha256(
            raw_output.encode("utf-8")
        ).hexdigest(),
        "real_tool_execution": False,
        "real_ticket_operations": False,
        "network_operations": False,
        "database_type": "temporary_sqlite",
        "checks": {},
        "request_ids": [],
    }

    temp_directory_name = None

    with tempfile.TemporaryDirectory(prefix="calltune_b25c_") as temp_directory:
        temp_directory_name = temp_directory
        temp_root = Path(temp_directory)

        approval_ledger = ApprovalLedger(
            db_path=temp_root / "approval.sqlite3",
            approver_ids=approver_ids,
            max_ttl_seconds=config["max_ttl_seconds"],
        )
        execution_ledger = ExecutionLedger(
            db_path=temp_root / "execution.sqlite3",
            approval_ledger=approval_ledger,
        )

        approval_adapter = ApprovalRuntimeAdapter(
            tool_runtime=runtime,
            approval_ledger=approval_ledger,
            requester_id=requester_id,
            parser=runtime.parser,
            expires_in_seconds=config["default_ttl_seconds"],
        )
        approval_service = ApprovalService(
            ledger=approval_ledger,
            actor_id=approver_id,
        )
        execution_adapter = ExecutionRuntimeAdapter(
            approval_ledger=approval_ledger,
            execution_ledger=execution_ledger,
            worker_id=WORKER_ID,
            executors={
                "create_ticket": lambda arguments: synthetic_create_ticket(
                    arguments, executor_calls
                )
            },
        )

        if approval_adapter.parser is not runtime.parser:
            raise AssertionError("Approval adapter did not reuse ToolRuntime parser")

        results["checks"]["real_policy_and_approval_modules_initialized"] = True
        results["checks"]["execution_modules_initialized"] = True
        results["checks"]["shared_parser_identity"] = True
        print("[PASS] Policy, runtime, approval and execution modules initialized")

        # 1. Model output enters the approval workflow.
        first_key = "b25c-approved-" + uuid.uuid4().hex
        pending_result = approval_adapter.process(
            raw_output,
            idempotency_key=first_key,
        )

        if pending_result.get("status") != "approval_pending":
            raise AssertionError(
                "Expected approval_pending, got "
                + repr(pending_result.get("status"))
            )
        if pending_result.get("executed") is not False:
            raise AssertionError("Tool executed before human approval")

        first_id = pending_result.get("approval_request", {}).get("request_id")
        if not isinstance(first_id, str) or not first_id:
            raise AssertionError("Approval request ID is missing")

        pending_record = approval_ledger.get_request(first_id)
        if pending_record.get("status") != "pending":
            raise AssertionError("Approval request was not persisted as pending")
        if not pending_record.get("arguments_sha256"):
            raise AssertionError("Approval argument digest is missing")

        results["checks"]["model_request_persisted_pending"] = True
        results["request_ids"].append(first_id)
        print("[PASS] Qwen3 request persisted as pending with SHA256")

        # 2. A pending request must not reach the executor.
        pending_execution = execution_adapter.execute_approved(first_id)
        if pending_execution.get("executed") is not False:
            raise AssertionError("Pending request was executed")
        if executor_calls:
            raise AssertionError("Executor was called before approval")

        results["checks"]["pending_request_blocked"] = True
        print("[PASS] Pending request blocked before execution")

        # 3. Independent approver approves; approval itself is not execution.
        approval_result = approval_service.approve(
            first_id,
            comment="Synthetic B2.5C integration approval",
        )
        approved_record = approval_ledger.get_request(first_id)

        if approved_record.get("status") != "approved":
            raise AssertionError("Approval state did not persist")
        if approval_result.get("execution_status") != "not_executed":
            raise AssertionError("Approval service incorrectly claims execution")

        results["checks"]["independent_approval_persisted"] = True
        print("[PASS] Independent approver approved the request")

        # 4. Only now can the host-provided synthetic callback be invoked.
        execution_result = execution_adapter.execute_approved(first_id)
        if execution_result.get("status") != "execution_succeeded":
            raise AssertionError(
                "Synthetic execution failed: "
                + repr(execution_result)
            )
        if execution_result.get("executed") is not True:
            raise AssertionError("Successful execution was not reported")

        execution_record = execution_ledger.get_execution(first_id)
        if execution_record.get("status") != "succeeded":
            raise AssertionError("Execution success was not persisted")
        if len(executor_calls) != 1:
            raise AssertionError("Synthetic executor call count is not one")

        results["checks"]["approved_request_executed"] = True
        results["checks"]["execution_success_persisted"] = True
        print("[PASS] Approved request executed through synthetic callback")
        print("[PASS] Execution success persisted")

        # 5. Replay must not invoke the executor a second time.
        duplicate_result = execution_adapter.execute_approved(first_id)
        if duplicate_result.get("executed") is not False:
            raise AssertionError("Duplicate execution was not blocked")
        if len(executor_calls) != 1:
            raise AssertionError("Duplicate request invoked executor again")

        results["checks"]["duplicate_execution_blocked"] = True
        print("[PASS] Duplicate execution blocked")

        # 6. A second request is rejected and must never execute.
        second_key = "b25c-rejected-" + uuid.uuid4().hex
        second_pending = approval_adapter.process(
            raw_output,
            idempotency_key=second_key,
        )
        if second_pending.get("status") != "approval_pending":
            raise AssertionError("Second request did not enter pending state")

        second_id = second_pending.get("approval_request", {}).get("request_id")
        if not isinstance(second_id, str) or not second_id or second_id == first_id:
            raise AssertionError("Second approval request ID is invalid")

        results["request_ids"].append(second_id)

        rejection_result = approval_service.reject(
            second_id,
            comment="Synthetic B2.5C integration rejection",
        )
        rejected_record = approval_ledger.get_request(second_id)

        if rejected_record.get("status") != "rejected":
            raise AssertionError("Rejection state did not persist")
        if rejection_result.get("execution_status") != "not_executed":
            raise AssertionError("Rejection service incorrectly claims execution")

        rejected_execution = execution_adapter.execute_approved(second_id)
        if rejected_execution.get("executed") is not False:
            raise AssertionError("Rejected request was executed")
        if len(executor_calls) != 1:
            raise AssertionError("Rejected request invoked executor")

        results["checks"]["rejected_request_blocked"] = True
        print("[PASS] Rejected request blocked")

        results["final_states"] = {
            first_id: {
                "approval": approved_record.get("status"),
                "execution": execution_record.get("status"),
            },
            second_id: {
                "approval": rejected_record.get("status"),
                "execution": "not_created",
            },
        }
        results["synthetic_executor_calls"] = len(executor_calls)
        results["status"] = "PASS"

    if temp_directory_name and Path(temp_directory_name).exists():
        raise AssertionError("Temporary databases were not cleaned up")

    results["checks"]["temporary_databases_cleaned"] = True
    results["timestamp_utc"] = datetime.now(timezone.utc).isoformat()

    report_directory = ROOT / "reports" / "itops"
    report_directory.mkdir(parents=True, exist_ok=True)
    report_path = report_directory / (
        "b25c_qwen_approval_execution_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
        + ".json"
    )
    report_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 76)
    print("B2.5C END-TO-END SUMMARY")
    print("=" * 76)
    for name, passed in results["checks"].items():
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")
    print("Synthetic executor calls:", results["synthetic_executor_calls"])
    print("Real ticket operations: NONE")
    print("Network operations: NONE")
    print("Temporary SQLite databases: CLEANED")
    print("Report:", report_path)
    print("\nB2.5C QWEN3 APPROVAL-EXECUTION E2E: PASS")
    print("=" * 76)


if __name__ == "__main__":
    main()
