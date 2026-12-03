# -*- coding: utf-8 -*-
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

try:
    from scripts.itops.approval_ledger import ApprovalLedger
    from scripts.itops.execution_ledger import (
        ExecutionConflict, ExecutionIntegrityError, ExecutionLedger,
        ExecutionNotAuthorized, ExecutionNotFound, UnauthorizedExecutionWorker)
except ImportError:
    from approval_ledger import ApprovalLedger
    from execution_ledger import (
        ExecutionConflict, ExecutionIntegrityError, ExecutionLedger,
        ExecutionNotAuthorized, ExecutionNotFound, UnauthorizedExecutionWorker)

class FakeClock:
    def __init__(self, now_ms=1_800_000_000_000): self.value = now_ms
    def __call__(self): return self.value
    def advance(self, seconds): self.value += seconds * 1000

class ExecutionLedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.clock = FakeClock()
        self.approvals = ApprovalLedger(
            self.root / "approvals.sqlite3", approver_ids={"reviewer_a"}, clock_ms=self.clock)
        self.execution_db = self.root / "executions.sqlite3"
        self.executions = ExecutionLedger(
            self.execution_db, approval_ledger=self.approvals, clock_ms=self.clock)

    def tearDown(self): self.temp.cleanup()

    @staticmethod
    def arguments():
        return {"title": "Synthetic B2.2 test", "description": "No real ticket operation",
                "severity": "low", "category": "other",
                "evidence_refs": ["EV-B22-SYNTHETIC-001"]}

    def create_request(self, approve=True):
        request_id = self.approvals.create_request(
            tool_name="create_ticket", arguments=self.arguments(),
            requested_by="local_test_operator") ["request_id"]
        if approve: self.approvals.approve(request_id, "reviewer_a")
        return request_id

    def test_001_pending_request_cannot_be_claimed(self):
        with self.assertRaises(ExecutionNotAuthorized):
            self.executions.claim(self.create_request(approve=False), "worker_a")

    def test_002_rejected_request_cannot_be_claimed(self):
        request_id = self.create_request(approve=False)
        self.approvals.reject(request_id, "reviewer_a")
        with self.assertRaises(ExecutionNotAuthorized):
            self.executions.claim(request_id, "worker_a")

    def test_003_approved_request_can_be_claimed_once(self):
        request_id = self.create_request()
        record = self.executions.claim(request_id, "worker_a")
        self.assertEqual(record["status"], "claimed")
        self.assertEqual(record["worker_id"], "worker_a")
        self.assertEqual(len(self.executions.list_events(request_id)), 1)

    def test_004_duplicate_claim_is_rejected(self):
        request_id = self.create_request()
        self.executions.claim(request_id, "worker_a")
        with self.assertRaises(ExecutionConflict):
            self.executions.claim(request_id, "worker_b")

    def test_005_concurrent_claim_has_exactly_one_winner(self):
        request_id = self.create_request()
        barrier, outcomes, lock = threading.Barrier(2), [], threading.Lock()
        def worker(worker_id):
            barrier.wait()
            try:
                self.executions.claim(request_id, worker_id)
                result = "claimed"
            except ExecutionConflict:
                result = "conflict"
            with lock: outcomes.append(result)
        threads = [threading.Thread(target=worker, args=(name,))
                   for name in ("worker_a", "worker_b")]
        for thread in threads: thread.start()
        for thread in threads: thread.join(timeout=10)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(outcomes.count("claimed"), 1)
        self.assertEqual(outcomes.count("conflict"), 1)

    def test_006_only_claiming_worker_can_complete(self):
        request_id = self.create_request()
        self.executions.claim(request_id, "worker_a")
        with self.assertRaises(UnauthorizedExecutionWorker):
            self.executions.mark_succeeded(request_id, "worker_b")

    def test_007_success_is_terminal_and_audited(self):
        request_id = self.create_request()
        self.executions.claim(request_id, "worker_a")
        result = self.executions.mark_succeeded(request_id, "worker_a", result_sha256="a" * 64)
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual([e["event_type"] for e in self.executions.list_events(request_id)],
                         ["claimed", "succeeded"])
        with self.assertRaises(ExecutionConflict): self.executions.claim(request_id, "worker_b")

    def test_008_failure_is_terminal_and_audited(self):
        request_id = self.create_request()
        self.executions.claim(request_id, "worker_a")
        result = self.executions.mark_failed(request_id, "worker_a", "synthetic_failure")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error_code"], "synthetic_failure")
        self.assertEqual([e["event_type"] for e in self.executions.list_events(request_id)],
                         ["claimed", "failed"])

    def test_009_record_survives_ledger_reinitialization(self):
        request_id = self.create_request()
        self.executions.claim(request_id, "worker_a")
        reopened = ExecutionLedger(self.execution_db, self.approvals, clock_ms=self.clock)
        self.assertEqual(reopened.get_execution(request_id)["status"], "claimed")

    def test_010_argument_digest_mismatch_fails_closed(self):
        request_id = self.create_request()
        tampered = dict(self.approvals.get_request(request_id))
        tampered["arguments"] = dict(tampered["arguments"])
        tampered["arguments"]["severity"] = "critical"
        class TamperedApprovalLedger:
            def get_request(self, _request_id): return tampered
        guarded = ExecutionLedger(self.root / "tampered.sqlite3", TamperedApprovalLedger(),
                                  clock_ms=self.clock)
        with self.assertRaises(ExecutionIntegrityError): guarded.claim(request_id, "worker_a")

    def test_011_execution_events_are_append_only(self):
        request_id = self.create_request()
        self.executions.claim(request_id, "worker_a")
        connection = sqlite3.connect(self.execution_db)
        try:
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute("UPDATE execution_events SET actor_id='tampered' WHERE event_id=1")
            connection.rollback()
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute("DELETE FROM execution_events WHERE event_id=1")
            connection.rollback()
        finally: connection.close()

    def test_012_execution_records_reject_illegal_mutation(self):
        request_id = self.create_request()
        self.executions.claim(request_id, "worker_a")
        connection = sqlite3.connect(self.execution_db)
        try:
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute(
                    "UPDATE execution_records SET status='claimed' WHERE approval_request_id=?",
                    (request_id,))
            connection.rollback()
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute(
                    "DELETE FROM execution_records WHERE approval_request_id=?",
                    (request_id,))
            connection.rollback()
        finally:
            connection.close()

    def test_013_unknown_execution_record_raises_not_found(self):
        with self.assertRaises(ExecutionNotFound): self.executions.get_execution("missing-request")

if __name__ == "__main__":
    unittest.main(verbosity=2)
