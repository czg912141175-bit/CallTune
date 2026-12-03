import sys
import tempfile
import threading
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ITOPS_DIR = PROJECT_ROOT / "scripts" / "itops"
sys.path.insert(0, str(ITOPS_DIR))

from approval_ledger import (
    ApprovalLedger,
    ApprovalConfigurationError,
    ApprovalNotFound,
    IdempotencyConflict,
    InvalidApprovalRequest,
    InvalidApprovalTransition,
    UnauthorizedApprover,
)


class FakeClock:
    def __init__(self, now_ms=1_800_000_000_000):
        self.value = now_ms

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds * 1000


class ApprovalLedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp.name) / "approval_ledger.sqlite3"
        self.clock = FakeClock()
        self.approvers = {"reviewer_a", "reviewer_b"}
        self.ledger = ApprovalLedger(
            self.db_path,
            approver_ids=self.approvers,
            clock_ms=self.clock,
        )

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def create_args():
        return {
            "title": "Synthetic SSH incident",
            "description": "Synthetic approval ledger test only",
            "severity": "high",
            "category": "linux",
            "evidence_refs": ["EV-SYN-001"],
        }

    def create_request(self, **kwargs):
        defaults = {
            "tool_name": "create_ticket",
            "arguments": self.create_args(),
            "requested_by": "operator_a",
        }
        defaults.update(kwargs)
        return self.ledger.create_request(**defaults)

    def test_001_create_request_is_pending_and_audited(self):
        record = self.create_request()
        self.assertTrue(record["created"])
        self.assertEqual(record["status"], "pending")
        self.assertEqual(record["requested_by"], "operator_a")
        events = self.ledger.list_events(record["request_id"])
        self.assertEqual([e["event_type"] for e in events], ["requested"])

    def test_002_only_registered_write_tools_are_accepted(self):
        with self.assertRaises(InvalidApprovalRequest):
            self.create_request(tool_name="search_logs")

    def test_003_empty_approver_allowlist_fails_closed(self):
        with self.assertRaises(ApprovalConfigurationError):
            ApprovalLedger(
                Path(self.temp.name) / "bad.sqlite3",
                approver_ids=set(),
                clock_ms=self.clock,
            )

    def test_004_invalid_requester_is_rejected(self):
        with self.assertRaises(InvalidApprovalRequest):
            self.create_request(requested_by="  ")

    def test_005_non_object_arguments_are_rejected(self):
        with self.assertRaises(InvalidApprovalRequest):
            self.create_request(arguments=["not", "an", "object"])

    def test_006_non_json_and_nonfinite_arguments_are_rejected(self):
        with self.assertRaises(InvalidApprovalRequest):
            self.create_request(arguments={"value": object()})
        with self.assertRaises(InvalidApprovalRequest):
            self.create_request(arguments={"value": float("nan")})

    def test_007_non_string_object_keys_are_rejected(self):
        with self.assertRaises(InvalidApprovalRequest):
            self.create_request(arguments={1: "not allowed"})

    def test_008_oversized_arguments_are_rejected(self):
        with self.assertRaises(InvalidApprovalRequest):
            self.create_request(arguments={"description": "x" * 70000})

    def test_009_authorized_independent_approver_can_approve(self):
        record = self.create_request()
        approved = self.ledger.approve(
            record["request_id"],
            "reviewer_a",
            "Reviewed synthetic evidence",
        )
        self.assertEqual(approved["status"], "approved")
        self.assertEqual(approved["decided_by"], "reviewer_a")
        self.assertEqual(approved["decision_comment"], "Reviewed synthetic evidence")
        self.assertIsNotNone(approved["decided_at_ms"])

    def test_010_requester_cannot_approve_own_request(self):
        record = self.create_request()
        with self.assertRaises(UnauthorizedApprover):
            self.ledger.approve(record["request_id"], "operator_a")
        self.assertEqual(self.ledger.get_request(record["request_id"])["status"], "pending")

    def test_011_untrusted_approver_is_rejected(self):
        record = self.create_request()
        with self.assertRaises(UnauthorizedApprover):
            self.ledger.approve(record["request_id"], "model_generated_admin")

    def test_012_authorized_independent_approver_can_reject(self):
        record = self.create_request()
        rejected = self.ledger.reject(
            record["request_id"],
            "reviewer_b",
            "Insufficient synthetic evidence",
        )
        self.assertEqual(rejected["status"], "rejected")
        self.assertEqual(rejected["decided_by"], "reviewer_b")

    def test_013_expired_request_cannot_be_approved(self):
        record = self.create_request(expires_in_seconds=5)
        self.clock.advance(5)
        result = self.ledger.approve(record["request_id"], "reviewer_a")
        self.assertEqual(result["status"], "expired")
        self.assertEqual(result["decided_by"], "system")
        self.assertEqual(
            [event["event_type"] for event in self.ledger.list_events(record["request_id"])],
            ["requested", "expired"],
        )

    def test_014_expiry_sweep_persists_terminal_state(self):
        first = self.create_request(idempotency_key="expiry-1", expires_in_seconds=2)
        second = self.create_request(idempotency_key="expiry-2", expires_in_seconds=3)
        self.clock.advance(3)
        self.assertEqual(self.ledger.expire_due(), 2)
        self.assertEqual(self.ledger.get_request(first["request_id"])["status"], "expired")
        self.assertEqual(self.ledger.get_request(second["request_id"])["status"], "expired")

    def test_015_terminal_state_cannot_be_changed(self):
        record = self.create_request()
        self.ledger.approve(record["request_id"], "reviewer_a")
        with self.assertRaises(InvalidApprovalTransition):
            self.ledger.reject(record["request_id"], "reviewer_b")

    def test_016_rejected_request_cannot_be_approved(self):
        record = self.create_request()
        self.ledger.reject(record["request_id"], "reviewer_a")
        with self.assertRaises(InvalidApprovalTransition):
            self.ledger.approve(record["request_id"], "reviewer_b")

    def test_017_idempotent_replay_returns_existing_request(self):
        first = self.create_request(idempotency_key="request-001")
        replay = self.create_request(idempotency_key="request-001")
        self.assertTrue(first["created"])
        self.assertFalse(replay["created"])
        self.assertEqual(first["request_id"], replay["request_id"])
        self.assertEqual(len(self.ledger.list_events(first["request_id"])), 1)

    def test_018_idempotency_key_reuse_with_different_payload_fails(self):
        self.create_request(idempotency_key="request-002")
        changed = self.create_args()
        changed["severity"] = "critical"
        with self.assertRaises(IdempotencyConflict):
            self.create_request(
                arguments=changed,
                idempotency_key="request-002",
            )

    def test_019_request_survives_ledger_reinitialization(self):
        record = self.create_request()
        reopened = ApprovalLedger(
            self.db_path,
            approver_ids=self.approvers,
            clock_ms=self.clock,
        )
        loaded = reopened.get_request(record["request_id"])
        self.assertEqual(loaded["status"], "pending")
        self.assertEqual(loaded["arguments"], self.create_args())

    def test_020_audit_events_are_append_only(self):
        record = self.create_request()
        import sqlite3
        connection = sqlite3.connect(self.db_path)
        try:
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute(
                    "UPDATE approval_events SET actor_id = 'tampered' WHERE request_id = ?",
                    (record["request_id"],),
                )
            connection.rollback()
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute(
                    "DELETE FROM approval_events WHERE request_id = ?",
                    (record["request_id"],),
                )
            connection.rollback()
        finally:
            connection.close()

    def test_021_pending_list_does_not_include_terminal_requests(self):
        pending = self.create_request(idempotency_key="pending-1")
        terminal = self.create_request(idempotency_key="terminal-1")
        self.ledger.reject(terminal["request_id"], "reviewer_a")
        results = self.ledger.list_pending()
        self.assertEqual([item["request_id"] for item in results], [pending["request_id"]])

    def test_022_unknown_request_raises_not_found(self):
        with self.assertRaises(ApprovalNotFound):
            self.ledger.get_request("missing-request")

    def test_023_invalid_ttl_is_rejected(self):
        with self.assertRaises(InvalidApprovalRequest):
            self.create_request(expires_in_seconds=True)
        with self.assertRaises(InvalidApprovalRequest):
            self.create_request(expires_in_seconds=900000)

    def test_024_concurrent_approval_allows_only_one_transition(self):
        record = self.create_request()
        barrier = threading.Barrier(2)
        outcomes = []
        outcome_lock = threading.Lock()

        def worker(approver):
            barrier.wait()
            try:
                self.ledger.approve(record["request_id"], approver)
                value = "approved"
            except InvalidApprovalTransition:
                value = "transition_rejected"
            with outcome_lock:
                outcomes.append(value)

        threads = [
            threading.Thread(target=worker, args=("reviewer_a",)),
            threading.Thread(target=worker, args=("reviewer_b",)),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)

        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(outcomes.count("approved"), 1)
        self.assertEqual(outcomes.count("transition_rejected"), 1)
        self.assertEqual(self.ledger.get_request(record["request_id"])["status"], "approved")

    def test_025_approval_does_not_claim_execution(self):
        record = self.create_request()
        approved = self.ledger.approve(record["request_id"], "reviewer_a")
        self.assertNotIn("executed", approved)
        self.assertNotIn("execution_result", approved)
        self.assertEqual(approved["status"], "approved")


if __name__ == "__main__":
    unittest.main(verbosity=2)
