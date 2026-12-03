import json
import sys
import tempfile
import unittest

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "itops"))

from approval_ledger import ApprovalLedger, UnauthorizedApprover
from approval_runtime_adapter import ApprovalRuntimeAdapter
from approval_service import ApprovalService
from policy_engine import PolicyEngine
from tool_runtime import ToolRuntime, ToolCallParser


class ApprovalWorkflowTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp.cleanup()

    def build_stack(self, requester="operator_a"):
        ledger = ApprovalLedger(
            Path(self.temp.name) / f"{requester}.sqlite3",
            approver_ids={"reviewer_a"},
        )

        parser = ToolCallParser()

        runtime = ToolRuntime(
            policy_engine=PolicyEngine(),
            principal_id=requester,
            parser=parser,
        )

        adapter = ApprovalRuntimeAdapter(
            tool_runtime=runtime,
            approval_ledger=ledger,
            requester_id=requester,
            parser=parser,
        )

        service = ApprovalService(
            ledger,
            actor_id="reviewer_a",
        )

        return ledger, adapter, service

    @staticmethod
    def ticket_call():
        return json.dumps({
            "name": "create_ticket",
            "arguments": {
                "title": "Synthetic B2.4 incident",
                "description": "End-to-end approval workflow test",
                "severity": "high",
                "category": "linux",
                "evidence_refs": ["EV-B24-001"],
            },
        })

    def test_001_complete_approval_lifecycle(self):
        ledger, adapter, service = self.build_stack()
        raw = self.ticket_call()

        # Model request -> policy -> adapter -> SQLite
        pending = adapter.process(
            raw,
            idempotency_key="b24-lifecycle-001",
        )

        self.assertEqual(pending["status"], "approval_pending")
        self.assertFalse(pending["executed"])

        request_id = pending["approval_request"]["request_id"]

        # Approver retrieves request
        listed = service.list_pending()
        self.assertEqual(listed["count"], 1)

        detail = service.get_request(request_id)
        self.assertEqual(detail["request"]["status"], "pending")

        # Audit trail before approval
        events = service.list_events(request_id)
        self.assertEqual(events["count"], 1)

        # Independent approver approves
        approved = service.approve(
            request_id,
            "B2.4 synthetic approval",
        )

        self.assertEqual(approved["request"]["status"], "approved")
        self.assertFalse(approved["executed"])

        # Replaying the original request must not execute it
        replay = adapter.process(
            raw,
            idempotency_key="b24-lifecycle-001",
        )

        self.assertEqual(
            replay["status"],
            "approval_approved_not_executed",
        )

        self.assertFalse(replay["executed"])

        final_record = ledger.get_request(request_id)
        self.assertEqual(final_record["status"], "approved")

        final_events = service.list_events(request_id)
        self.assertGreaterEqual(final_events["count"], 2)

    def test_002_complete_rejection_lifecycle(self):
        ledger, adapter, service = self.build_stack()
        raw = self.ticket_call()

        pending = adapter.process(
            raw,
            idempotency_key="b24-reject-001",
        )

        request_id = pending["approval_request"]["request_id"]

        rejected = service.reject(
            request_id,
            "Insufficient evidence",
        )

        self.assertEqual(rejected["request"]["status"], "rejected")

        replay = adapter.process(
            raw,
            idempotency_key="b24-reject-001",
        )

        self.assertEqual(replay["status"], "approval_rejected")
        self.assertFalse(replay["executed"])

        self.assertEqual(
            ledger.get_request(request_id)["status"],
            "rejected",
        )

    def test_003_self_approval_denied(self):
        ledger, adapter, service = self.build_stack(
            requester="reviewer_a",
        )

        pending = adapter.process(
            self.ticket_call(),
            idempotency_key="b24-self-approval",
        )

        request_id = pending["approval_request"]["request_id"]

        with self.assertRaises(UnauthorizedApprover):
            service.approve(request_id)

        self.assertEqual(
            ledger.get_request(request_id)["status"],
            "pending",
        )

    def test_004_idempotent_replay(self):
        ledger, adapter, service = self.build_stack()
        raw = self.ticket_call()

        first = adapter.process(
            raw,
            idempotency_key="b24-idempotent",
        )

        second = adapter.process(
            raw,
            idempotency_key="b24-idempotent",
        )

        self.assertEqual(
            first["approval_request"]["request_id"],
            second["approval_request"]["request_id"],
        )

        self.assertTrue(first["approval_request"]["created"])
        self.assertFalse(second["approval_request"]["created"])

        self.assertEqual(len(ledger.list_pending()), 1)

    def test_005_read_only_request_bypasses_approval(self):
        ledger, adapter, service = self.build_stack()

        raw = json.dumps({
            "name": "search_logs",
            "arguments": {
                "source": "Linux",
                "query": "authentication failure",
                "limit": 5,
            },
        })

        result = adapter.process(raw)

        self.assertEqual(
            result["status"],
            "policy_allowed_not_executed",
        )

        self.assertEqual(ledger.list_pending(), [])

    def test_006_update_ticket_enters_approval(self):
        ledger, adapter, service = self.build_stack()

        raw = json.dumps({
            "name": "update_ticket",
            "arguments": {
                "ticket_id": "TKT-SYNTH-001",
                "status": "in_progress",
            },
        })

        result = adapter.process(
            raw,
            idempotency_key="b24-update-001",
        )

        self.assertEqual(result["status"], "approval_pending")

        record = ledger.get_request(
            result["approval_request"]["request_id"]
        )

        self.assertEqual(record["tool_name"], "update_ticket")
        self.assertEqual(record["status"], "pending")
        self.assertFalse(result["executed"])

    def test_007_approved_request_not_in_pending_queue(self):
        ledger, adapter, service = self.build_stack()

        pending = adapter.process(
            self.ticket_call(),
            idempotency_key="b24-queue-001",
        )

        request_id = pending["approval_request"]["request_id"]

        service.approve(request_id)

        queue = service.list_pending()

        self.assertEqual(queue["count"], 0)

    def test_008_approval_events_are_auditable(self):
        ledger, adapter, service = self.build_stack()

        pending = adapter.process(
            self.ticket_call(),
            idempotency_key="b24-audit-001",
        )

        request_id = pending["approval_request"]["request_id"]

        service.approve(request_id, "Audit test")

        events = service.list_events(request_id)

        self.assertGreaterEqual(events["count"], 2)

        record = service.get_request(request_id)

        self.assertEqual(
            record["request"]["decided_by"],
            "reviewer_a",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
