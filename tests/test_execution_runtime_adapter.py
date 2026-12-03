# -*- coding: utf-8 -*-
"""Synthetic-only tests for ExecutionRuntimeAdapter."""

from __future__ import annotations

# CALLTUNE_STAGE3D_B24_IMPORT_BOOTSTRAP
import sys as _calltune_sys
from pathlib import Path as _calltune_Path
_calltune_itops_dir = str(
    _calltune_Path(__file__).resolve().parents[1]
    / "scripts" / "itops"
)
if _calltune_itops_dir not in _calltune_sys.path:
    _calltune_sys.path.insert(0, _calltune_itops_dir)
del _calltune_itops_dir, _calltune_Path, _calltune_sys


import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

# CALLTUNE_TEST_IMPORT_PATH_BOOTSTRAP
# unittest discover -s tests adds tests/ to sys.path, not scripts/itops/.
# Add the project module directory before importing existing modules.
import sys

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_ITOPS_DIR = _PROJECT_ROOT / "scripts" / "itops"
for _module_path in (str(_ITOPS_DIR), str(_PROJECT_ROOT)):
    if _module_path not in sys.path:
        sys.path.insert(0, _module_path)

from approval_ledger import ApprovalLedger
from execution_ledger import ExecutionLedger
from execution_runtime_adapter import ExecutionRuntimeAdapter


class ExecutionRuntimeAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="calltune_b23_test_")
        root = Path(self.temp.name)
        self.approval_ledger = ApprovalLedger(
            db_path=root / "approval.sqlite3",
            approver_ids={"local_test_approver"},
        )
        self.execution_ledger = ExecutionLedger(
            db_path=root / "execution.sqlite3",
            approval_ledger=self.approval_ledger,
        )
        self.arguments = {
            "title": "Synthetic B2.3 test",
            "description": "No real incident and no external ticket operation",
            "severity": "low",
            "category": "other",
            "evidence_refs": ["EV-B23-SYNTHETIC-001"],
        }

    def tearDown(self):
        self.temp.cleanup()

    def create_request(self, status="approved"):
        record = self.approval_ledger.create_request(
            tool_name="create_ticket",
            arguments=self.arguments,
            requested_by="local_test_operator",
        )
        request_id = record["request_id"]
        if status == "approved":
            self.approval_ledger.approve(
                request_id,
                approver_id="local_test_approver",
                comment="Synthetic test approval",
            )
        elif status == "rejected":
            self.approval_ledger.reject(
                request_id,
                approver_id="local_test_approver",
                comment="Synthetic test rejection",
            )
        elif status != "pending":
            raise ValueError(status)
        return request_id

    def adapter(self, handlers=None):
        if handlers is None:
            handlers = {
                "create_ticket": lambda args: {
                    "ticket_id": "SYNTHETIC-001",
                    "accepted": True,
                }
            }
        return ExecutionRuntimeAdapter(
            approval_ledger=self.approval_ledger,
            execution_ledger=self.execution_ledger,
            worker_id="local_test_worker",
            executors=handlers,
        )

    def test_001_pending_request_is_not_executed(self):
        request_id = self.create_request("pending")
        calls = []
        adapter = self.adapter({
            "create_ticket": lambda args: calls.append(args)
        })
        result = adapter.execute_approved(request_id)
        self.assertEqual(result["status"], "not_executable")
        self.assertFalse(result["executed"])
        self.assertEqual(calls, [])

    def test_002_rejected_request_is_not_executed(self):
        request_id = self.create_request("rejected")
        calls = []
        adapter = self.adapter({
            "create_ticket": lambda args: calls.append(args)
        })
        result = adapter.execute_approved(request_id)
        self.assertEqual(result["status"], "not_executable")
        self.assertFalse(result["executed"])
        self.assertEqual(calls, [])

    def test_003_approved_request_runs_host_synthetic_executor(self):
        request_id = self.create_request("approved")
        calls = []

        def synthetic_executor(arguments):
            calls.append(arguments)
            return {"ticket_id": "SYNTHETIC-002", "created": True}

        result = self.adapter({
            "create_ticket": synthetic_executor
        }).execute_approved(request_id)

        self.assertEqual(result["status"], "execution_succeeded")
        self.assertTrue(result["executed"])
        self.assertEqual(result["tool_name"], "create_ticket")
        self.assertEqual(len(result["result_sha256"]), 64)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0], self.arguments)
        execution = self.execution_ledger.get_execution(request_id)
        self.assertEqual(execution["status"], "succeeded")

    def test_004_duplicate_execution_does_not_call_executor_twice(self):
        request_id = self.create_request("approved")
        calls = []

        def synthetic_executor(arguments):
            calls.append(arguments)
            return {"ok": True}

        adapter = self.adapter({"create_ticket": synthetic_executor})
        first = adapter.execute_approved(request_id)
        second = adapter.execute_approved(request_id)

        self.assertEqual(first["status"], "execution_succeeded")
        self.assertNotEqual(second["status"], "execution_succeeded")
        self.assertEqual(len(calls), 1)

    def test_005_missing_executor_does_not_claim_request(self):
        request_id = self.create_request("approved")
        result = self.adapter({}).execute_approved(request_id)
        self.assertEqual(result["status"], "executor_unavailable")
        self.assertFalse(result["executed"])
        with self.assertRaises(Exception):
            self.execution_ledger.get_execution(request_id)

    def test_006_executor_exception_is_recorded_as_failure(self):
        request_id = self.create_request("approved")

        def failing_executor(arguments):
            raise RuntimeError("synthetic failure")

        result = self.adapter({
            "create_ticket": failing_executor
        }).execute_approved(request_id)

        self.assertEqual(result["status"], "execution_failed")
        self.assertTrue(result["executed"])
        self.assertEqual(result["error_type"], "RuntimeError")
        execution = self.execution_ledger.get_execution(request_id)
        self.assertEqual(execution["status"], "failed")

    def test_007_non_json_executor_result_is_recorded_as_failure(self):
        request_id = self.create_request("approved")
        result = self.adapter({
            "create_ticket": lambda args: object()
        }).execute_approved(request_id)

        self.assertEqual(result["status"], "execution_failed")
        self.assertTrue(result["executed"])
        execution = self.execution_ledger.get_execution(request_id)
        self.assertEqual(execution["status"], "failed")

    def test_008_argument_digest_mismatch_fails_before_claim(self):
        request_id = self.create_request("approved")
        original_get = self.approval_ledger.get_request

        def tampered_get(request):
            record = original_get(request)
            record["arguments"]["title"] = "tampered after approval"
            return record

        calls = []
        with patch.object(
            self.approval_ledger,
            "get_request",
            side_effect=tampered_get,
        ):
            result = self.adapter({
                "create_ticket": lambda args: calls.append(args)
            }).execute_approved(request_id)

        self.assertEqual(result["status"], "approval_integrity_error")
        self.assertFalse(result["executed"])
        self.assertEqual(calls, [])
        with self.assertRaises(Exception):
            self.execution_ledger.get_execution(request_id)

    def test_009_non_write_executor_registration_is_rejected(self):
        with self.assertRaises(ValueError):
            self.adapter({
                "search_logs": lambda args: {"logs": []}
            })

    def test_010_invalid_request_identifier_is_rejected(self):
        result = self.adapter().execute_approved({"request_id": "not accepted"})
        self.assertEqual(result["status"], "invalid_request")
        self.assertFalse(result["executed"])


if __name__ == "__main__":
    unittest.main()
