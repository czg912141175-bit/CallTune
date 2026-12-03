"""Synthetic B2.5C approval-to-execution integration tests."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ITOPS = ROOT / "scripts" / "itops"
if str(ITOPS) not in sys.path:
    sys.path.insert(0, str(ITOPS))


from policy_engine import PolicyEngine
from tool_runtime import ToolRuntime
from approval_ledger import ApprovalLedger
from approval_runtime_adapter import ApprovalRuntimeAdapter
from approval_service import ApprovalService
from execution_ledger import ExecutionLedger, ExecutionNotFound
from execution_runtime_adapter import ExecutionRuntimeAdapter


REQUESTER_ID = "local_test_operator"
APPROVER_ID = "local_test_approver"
WORKER_ID = "local_test_worker"

SYNTHETIC_TOOL_CALL = json.dumps(
    {
        "name": "create_ticket",
        "arguments": {
            "title": "Synthetic B2.5C integration test",
            "description": (
                "Synthetic-only validation; no real incident and "
                "no external ticket operation"
            ),
            "severity": "low",
            "category": "other",
            "evidence_refs": ["EV-B25C-SYNTHETIC-001"],
        },
    },
    separators=(",", ":"),
)


class Stage3DB25CApprovalExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="calltune_b25c_test_")
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)

        self.approval_ledger = ApprovalLedger(
            db_path=root / "approval.sqlite3",
            approver_ids={APPROVER_ID},
        )
        self.execution_ledger = ExecutionLedger(
            db_path=root / "execution.sqlite3",
            approval_ledger=self.approval_ledger,
        )

        self.runtime = ToolRuntime(
            policy_engine=PolicyEngine(),
            principal_id=REQUESTER_ID,
        )
        self.approval_adapter = ApprovalRuntimeAdapter(
            tool_runtime=self.runtime,
            approval_ledger=self.approval_ledger,
            requester_id=REQUESTER_ID,
            parser=self.runtime.parser,
        )
        self.approval_service = ApprovalService(
            ledger=self.approval_ledger,
            actor_id=APPROVER_ID,
        )

        self.executor_calls = []
        self.execution_adapter = self.build_execution_adapter()

    def synthetic_executor(self, arguments):
        self.executor_calls.append(copy.deepcopy(arguments))
        return {
            "simulated": True,
            "synthetic_ticket_id": (
                f"SYNTHETIC-TEST-{len(self.executor_calls):03d}"
            ),
        }

    def build_execution_adapter(self, executors=None, approval_ledger=None):
        if executors is None:
            executors = {"create_ticket": self.synthetic_executor}
        if approval_ledger is None:
            approval_ledger = self.approval_ledger

        return ExecutionRuntimeAdapter(
            approval_ledger=approval_ledger,
            execution_ledger=self.execution_ledger,
            worker_id=WORKER_ID,
            executors=executors,
        )

    def submit_pending(self, key="b25c-test-request"):
        result = self.approval_adapter.process(
            SYNTHETIC_TOOL_CALL,
            idempotency_key=key,
        )
        self.assertEqual(result.get("status"), "approval_pending")
        self.assertIs(result.get("executed"), False)

        request_id = result.get("approval_request", {}).get("request_id")
        self.assertIsInstance(request_id, str)
        self.assertTrue(request_id)
        return request_id

    def assert_no_execution_record(self, request_id):
        with self.assertRaises(ExecutionNotFound):
            self.execution_ledger.get_execution(request_id)

    def test_001_pending_request_cannot_execute(self):
        request_id = self.submit_pending()
        result = self.execution_adapter.execute_approved(request_id)

        self.assertEqual(result.get("status"), "not_executable")
        self.assertEqual(result.get("reason_code"), "approval_not_approved")
        self.assertIs(result.get("executed"), False)
        self.assertEqual(self.executor_calls, [])
        self.assert_no_execution_record(request_id)

    def test_002_rejected_request_cannot_execute(self):
        request_id = self.submit_pending()
        self.approval_service.reject(request_id, comment="Synthetic rejection")

        result = self.execution_adapter.execute_approved(request_id)

        self.assertEqual(result.get("status"), "not_executable")
        self.assertIs(result.get("executed"), False)
        self.assertEqual(self.executor_calls, [])
        self.assert_no_execution_record(request_id)

    def test_003_approved_request_executes_and_persists_success(self):
        request_id = self.submit_pending()
        approval_result = self.approval_service.approve(
            request_id,
            comment="Synthetic approval",
        )

        self.assertEqual(
            approval_result.get("execution_status"),
            "not_executed",
        )
        self.assertEqual(
            self.approval_ledger.get_request(request_id).get("status"),
            "approved",
        )

        result = self.execution_adapter.execute_approved(request_id)

        self.assertEqual(result.get("status"), "execution_succeeded")
        self.assertIs(result.get("executed"), True)
        self.assertEqual(len(self.executor_calls), 1)
        self.assertEqual(
            self.execution_ledger.get_execution(request_id).get("status"),
            "succeeded",
        )

    def test_004_duplicate_execution_does_not_call_executor_twice(self):
        request_id = self.submit_pending()
        self.approval_service.approve(request_id)

        first = self.execution_adapter.execute_approved(request_id)
        second = self.execution_adapter.execute_approved(request_id)

        self.assertEqual(first.get("status"), "execution_succeeded")
        self.assertIs(second.get("executed"), False)
        self.assertEqual(len(self.executor_calls), 1)

    def test_005_missing_executor_does_not_claim_request(self):
        request_id = self.submit_pending()
        self.approval_service.approve(request_id)
        adapter = self.build_execution_adapter(executors={})

        result = adapter.execute_approved(request_id)

        self.assertEqual(result.get("status"), "executor_unavailable")
        self.assertIs(result.get("executed"), False)
        self.assert_no_execution_record(request_id)
        self.assertEqual(self.executor_calls, [])

    def test_006_executor_exception_is_recorded_as_failure(self):
        request_id = self.submit_pending()
        self.approval_service.approve(request_id)

        def failing_executor(_arguments):
            raise RuntimeError("Synthetic executor failure")

        adapter = self.build_execution_adapter(
            executors={"create_ticket": failing_executor}
        )
        result = adapter.execute_approved(request_id)

        self.assertEqual(result.get("status"), "execution_failed")
        self.assertIs(result.get("executed"), True)
        self.assertEqual(
            self.execution_ledger.get_execution(request_id).get("status"),
            "failed",
        )

    def test_007_argument_digest_mismatch_fails_before_claim(self):
        request_id = self.submit_pending()
        self.approval_service.approve(request_id)

        class TamperedApprovalView:
            def get_request(inner_self, requested_id):
                record = self.approval_ledger.get_request(requested_id)
                record["arguments"]["title"] = "Tampered after approval"
                return record

        adapter = self.build_execution_adapter(
            approval_ledger=TamperedApprovalView()
        )
        result = adapter.execute_approved(request_id)

        self.assertEqual(result.get("status"), "approval_integrity_error")
        self.assertEqual(
            result.get("reason_code"),
            "approved_arguments_digest_mismatch",
        )
        self.assertIs(result.get("executed"), False)
        self.assertEqual(self.executor_calls, [])
        self.assert_no_execution_record(request_id)


if __name__ == "__main__":
    unittest.main(verbosity=2)
