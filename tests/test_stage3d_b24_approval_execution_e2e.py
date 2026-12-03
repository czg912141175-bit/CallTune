# -*- coding: utf-8 -*-
# Stage 3D-B2.4 approval-to-execution integration tests.
# All executors in this module are synthetic in-memory callbacks. No external
# ticket system, network service, model, or production database is contacted.

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

# CALLTUNE_STAGE3D_B24_IMPORT_BOOTSTRAP
_ITOPS_DIR = str(Path(__file__).resolve().parents[1] / "scripts" / "itops")
if _ITOPS_DIR not in sys.path:
    sys.path.insert(0, _ITOPS_DIR)

from approval_ledger import ApprovalLedger
from approval_runtime_adapter import ApprovalRuntimeAdapter
from approval_service import ApprovalService
from execution_ledger import ExecutionLedger, ExecutionNotFound
from execution_runtime_adapter import ExecutionRuntimeAdapter
from policy_engine import PolicyEngine
from tool_runtime import ToolRuntime


class Stage3DB24ApprovalExecutionE2ETests(unittest.TestCase):
    REQUESTER_ID = "local_test_operator"
    APPROVER_ID = "local_test_approver"
    WORKER_ID = "local_test_worker"

    @classmethod
    def raw_tool_call(cls):
        payload = {
            "name": "create_ticket",
            "arguments": {
                "title": "Synthetic B2.4 approval-execution test",
                "description": (
                    "Synthetic-only test; no real incident and no external "
                    "ticket operation"
                ),
                "severity": "low",
                "category": "other",
                "evidence_refs": ["EV-B24-SYNTHETIC-001"],
            },
        }
        return json.dumps(payload, ensure_ascii=False)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="calltune_b24_")
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)

        self.approval_ledger = ApprovalLedger(
            db_path=root / "approval.sqlite3",
            approver_ids={self.APPROVER_ID},
        )
        self.execution_ledger = ExecutionLedger(
            db_path=root / "execution.sqlite3",
            approval_ledger=self.approval_ledger,
        )

        self.tool_runtime = ToolRuntime(
            policy_engine=PolicyEngine(),
            principal_id=self.REQUESTER_ID,
        )
        self.approval_adapter = ApprovalRuntimeAdapter(
            tool_runtime=self.tool_runtime,
            approval_ledger=self.approval_ledger,
            requester_id=self.REQUESTER_ID,
            parser=self.tool_runtime.parser,
        )
        self.approval_service = ApprovalService(
            ledger=self.approval_ledger,
            actor_id=self.APPROVER_ID,
        )

        self.executor_calls = []
        self.execution_adapter = self.build_execution_adapter(
            {"create_ticket": self.synthetic_executor}
        )

    def synthetic_executor(self, arguments):
        self.executor_calls.append(copy.deepcopy(arguments))
        return {
            "ticket_id": "SYNTHETIC-B24-001",
            "accepted": True,
            "external_operation": False,
        }

    def build_execution_adapter(self, executors=None, approval_ledger=None):
        if executors is None:
            executors = {"create_ticket": self.synthetic_executor}
        return ExecutionRuntimeAdapter(
            approval_ledger=(
                self.approval_ledger if approval_ledger is None else approval_ledger
            ),
            execution_ledger=self.execution_ledger,
            worker_id=self.WORKER_ID,
            executors=executors,
        )

    def submit_pending(self, key="b24-test-request"):
        result = self.approval_adapter.process(
            self.raw_tool_call(),
            idempotency_key=key,
        )
        self.assertEqual(result.get("status"), "approval_pending", result)
        self.assertFalse(result.get("executed", True), result)
        return result["approval_request"]["request_id"]

    def submit_approved(self, key="b24-test-approved"):
        request_id = self.submit_pending(key)
        decision = self.approval_service.approve(
            request_id,
            comment="Synthetic B2.4 integration-test approval",
        )
        self.assertEqual(decision["request"]["status"], "approved")
        self.assertEqual(decision.get("execution_status"), "not_executed")
        return request_id

    def assert_no_execution_record(self, request_id):
        with self.assertRaises(ExecutionNotFound):
            self.execution_ledger.get_execution(request_id)

    def test_001_pending_request_cannot_execute(self):
        request_id = self.submit_pending("b24-pending")
        result = self.execution_adapter.execute_approved(request_id)

        self.assertEqual(result["status"], "not_executable")
        self.assertEqual(result["reason_code"], "approval_not_approved")
        self.assertFalse(result["executed"])
        self.assertEqual(self.executor_calls, [])
        self.assert_no_execution_record(request_id)

    def test_002_rejected_request_cannot_execute(self):
        request_id = self.submit_pending("b24-rejected")
        decision = self.approval_service.reject(
            request_id,
            comment="Synthetic rejection test",
        )
        self.assertEqual(decision["request"]["status"], "rejected")

        result = self.execution_adapter.execute_approved(request_id)

        self.assertEqual(result["status"], "not_executable")
        self.assertEqual(result["reason_code"], "approval_not_approved")
        self.assertFalse(result["executed"])
        self.assertEqual(self.executor_calls, [])
        self.assert_no_execution_record(request_id)

    def test_003_approved_request_executes_and_persists_success(self):
        request_id = self.submit_approved("b24-success")

        result = self.execution_adapter.execute_approved(request_id)

        self.assertEqual(result["status"], "execution_succeeded", result)
        self.assertEqual(result["reason_code"], "approved_request_executed")
        self.assertTrue(result["executed"])
        self.assertEqual(result["tool_name"], "create_ticket")
        self.assertEqual(result["execution"]["status"], "succeeded")
        self.assertEqual(len(self.executor_calls), 1)
        self.assertEqual(
            self.executor_calls[0]["evidence_refs"],
            ["EV-B24-SYNTHETIC-001"],
        )
        self.assertEqual(
            self.approval_ledger.get_request(request_id)["status"],
            "approved",
        )

    def test_004_duplicate_execution_does_not_call_executor_twice(self):
        request_id = self.submit_approved("b24-duplicate")

        first = self.execution_adapter.execute_approved(request_id)
        second = self.execution_adapter.execute_approved(request_id)

        self.assertEqual(first["status"], "execution_succeeded", first)
        self.assertEqual(second["status"], "execution_claim_rejected", second)
        self.assertFalse(second["executed"])
        self.assertEqual(len(self.executor_calls), 1)
        self.assertEqual(
            self.execution_ledger.get_execution(request_id)["status"],
            "succeeded",
        )

    def test_005_missing_executor_does_not_claim_request(self):
        request_id = self.submit_approved("b24-no-executor")
        adapter = self.build_execution_adapter(executors={})

        result = adapter.execute_approved(request_id)

        self.assertEqual(result["status"], "executor_unavailable")
        self.assertEqual(result["reason_code"], "host_executor_not_registered")
        self.assertFalse(result["executed"])
        self.assertEqual(self.executor_calls, [])
        self.assert_no_execution_record(request_id)

    def test_006_executor_exception_is_recorded_as_failure(self):
        request_id = self.submit_approved("b24-executor-error")

        def failing_executor(_arguments):
            self.executor_calls.append("called")
            raise RuntimeError("synthetic executor failure")

        adapter = self.build_execution_adapter(
            {"create_ticket": failing_executor}
        )
        result = adapter.execute_approved(request_id)

        self.assertEqual(result["status"], "execution_failed", result)
        self.assertEqual(result["reason_code"], "host_executor_failed")
        self.assertTrue(result["executed"])
        self.assertEqual(result["error_type"], "RuntimeError")
        self.assertEqual(
            self.execution_ledger.get_execution(request_id)["status"],
            "failed",
        )
        self.assertEqual(self.executor_calls, ["called"])

    def test_007_non_json_executor_result_is_recorded_as_failure(self):
        request_id = self.submit_approved("b24-invalid-result")

        def invalid_result_executor(_arguments):
            self.executor_calls.append("called")
            return {"not_json_number": float("nan")}

        adapter = self.build_execution_adapter(
            {"create_ticket": invalid_result_executor}
        )
        result = adapter.execute_approved(request_id)

        self.assertEqual(result["status"], "execution_failed", result)
        self.assertEqual(
            result["reason_code"],
            "host_executor_returned_invalid_result",
        )
        self.assertTrue(result["executed"])
        self.assertEqual(
            self.execution_ledger.get_execution(request_id)["status"],
            "failed",
        )
        self.assertEqual(self.executor_calls, ["called"])

    def test_008_argument_digest_mismatch_fails_before_claim(self):
        request_id = self.submit_approved("b24-digest-mismatch")
        real_ledger = self.approval_ledger

        class TamperedApprovalLedger:
            def get_request(_self, requested_id):
                record = copy.deepcopy(real_ledger.get_request(requested_id))
                arguments = record.get("arguments")

                if isinstance(arguments, dict):
                    changed = arguments
                elif isinstance(arguments, str):
                    changed = json.loads(arguments)
                else:
                    changed = json.loads(record["arguments_json"])

                changed["severity"] = "critical"
                record["arguments"] = changed
                return record

        adapter = self.build_execution_adapter(
            approval_ledger=TamperedApprovalLedger()
        )
        result = adapter.execute_approved(request_id)

        self.assertEqual(result["status"], "approval_integrity_error")
        self.assertEqual(
            result["reason_code"],
            "approved_arguments_digest_mismatch",
        )
        self.assertFalse(result["executed"])
        self.assertEqual(self.executor_calls, [])
        self.assert_no_execution_record(request_id)


if __name__ == "__main__":
    unittest.main(verbosity=2)
