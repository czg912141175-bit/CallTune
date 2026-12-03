import sys
import tempfile
import unittest

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "itops"))

from approval_ledger import (
    ApprovalLedger,
    UnauthorizedApprover,
    ApprovalNotFound,
    InvalidApprovalTransition,
)
from approval_service import (
    ApprovalService,
    ApprovalAccessDenied,
)


class ApprovalServiceTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()

        self.ledger = ApprovalLedger(
            Path(self.temp.name) / "service_test.sqlite3",
            approver_ids={"reviewer_a", "reviewer_b"},
        )

        self.service = ApprovalService(
            self.ledger,
            actor_id="reviewer_a",
        )

    def tearDown(self):
        self.temp.cleanup()

    def create_request(self, requester="operator_a", key=None):
        return self.ledger.create_request(
            tool_name="create_ticket",
            arguments={
                "title": "Synthetic test incident",
                "description": "B2.3 service validation",
                "severity": "high",
                "category": "linux",
                "evidence_refs": ["EV-B23-001"],
            },
            requested_by=requester,
            idempotency_key=key,
        )

    def test_001_unauthorized_actor_rejected(self):
        with self.assertRaises(ApprovalAccessDenied):
            ApprovalService(
                self.ledger,
                actor_id="unauthorized_user",
            )

    def test_002_list_pending(self):
        record = self.create_request()

        result = self.service.list_pending()

        self.assertEqual(result["count"], 1)
        self.assertEqual(
            result["requests"][0]["request_id"],
            record["request_id"],
        )
        self.assertFalse(result["executed"])

    def test_003_get_request(self):
        record = self.create_request()

        result = self.service.get_request(
            record["request_id"]
        )

        self.assertEqual(
            result["request"]["status"],
            "pending",
        )

        self.assertEqual(
            result["request"]["arguments"]["title"],
            "Synthetic test incident",
        )

    def test_004_list_audit_events(self):
        record = self.create_request()

        result = self.service.list_events(
            record["request_id"]
        )

        self.assertEqual(result["count"], 1)
        self.assertEqual(
            result["events"][0]["event_type"],
            "requested",
        )

    def test_005_approve_request(self):
        record = self.create_request()

        result = self.service.approve(
            record["request_id"],
            "Synthetic approval",
        )

        self.assertEqual(
            result["request"]["status"],
            "approved",
        )

        self.assertEqual(
            result["request"]["decided_by"],
            "reviewer_a",
        )

        self.assertFalse(result["executed"])
        self.assertEqual(
            result["execution_status"],
            "not_executed",
        )

    def test_006_reject_request(self):
        record = self.create_request()

        result = self.service.reject(
            record["request_id"],
            "Insufficient evidence",
        )

        self.assertEqual(
            result["request"]["status"],
            "rejected",
        )

        self.assertFalse(result["executed"])

    def test_007_self_approval_rejected(self):
        record = self.create_request(
            requester="reviewer_a",
        )

        with self.assertRaises(UnauthorizedApprover):
            self.service.approve(record["request_id"])

        self.assertEqual(
            self.ledger.get_request(
                record["request_id"]
            )["status"],
            "pending",
        )

    def test_008_terminal_state_cannot_be_changed(self):
        record = self.create_request()

        self.service.approve(record["request_id"])

        with self.assertRaises(InvalidApprovalTransition):
            self.service.reject(record["request_id"])

    def test_009_unknown_request_rejected(self):
        with self.assertRaises(ApprovalNotFound):
            self.service.get_request("unknown-request")

    def test_010_pending_list_excludes_terminal(self):
        first = self.create_request(key="b23-first")
        second = self.create_request(key="b23-second")

        self.service.reject(first["request_id"])

        result = self.service.list_pending()

        ids = [
            item["request_id"]
            for item in result["requests"]
        ]

        self.assertEqual(ids, [second["request_id"]])

    def test_011_invalid_pending_limit(self):
        with self.assertRaises(Exception):
            self.service.list_pending(limit=0)

    def test_012_no_execution_interface(self):
        self.assertFalse(hasattr(self.service, "execute"))
        self.assertFalse(hasattr(self.ledger, "execute"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
