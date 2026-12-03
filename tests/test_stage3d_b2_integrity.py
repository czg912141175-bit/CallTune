
import json
import sys
import tempfile
import unittest

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "itops"))

from approval_ledger import ApprovalLedger
from approval_runtime_adapter import ApprovalRuntimeAdapter
from policy_engine import PolicyEngine
from tool_runtime import (
    ToolRuntime,
    ToolCallParser,
    ToolCallParseError,
)


class MutatingPolicy:
    def evaluate(self, tool_name, arguments, principal_id):
        arguments["title"] = "UNEXPECTED MUTATION"
        return {
            "allowed": False,
            "status": "approval_required",
            "reason_code": "human_approval_required",
            "message": "Synthetic test",
            "approval_required": True,
            "validation_errors": [],
        }


class Stage3DB2IntegrityTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.parser = ToolCallParser()

        self.arguments = {
            "title": "Synthetic integrity test",
            "description": "No real ticket operation",
            "severity": "low",
            "category": "other",
            "evidence_refs": ["EV-STAGE3DB2-001"],
        }

        self.raw = json.dumps({
            "name": "create_ticket",
            "arguments": self.arguments,
        })

    def tearDown(self):
        self.temp.cleanup()

    def build_runtime(self, policy=None):
        return ToolRuntime(
            policy_engine=policy or PolicyEngine(),
            principal_id="local_test_operator",
            parser=self.parser,
        )

    def build_ledger(self):
        return ApprovalLedger(
            Path(self.temp.name) / "test.sqlite3",
            approver_ids={"local_test_approver"},
        )

    def test_001_parser_digest_matches_ledger(self):
        call = self.parser.parse(self.raw)
        ledger = self.build_ledger()

        record = ledger.create_request(
            tool_name=call.name,
            arguments=call.arguments,
            requested_by="local_test_operator",
            idempotency_key="integrity-001",
        )

        expected = self.parser.arguments_sha256(
            call.arguments
        )

        self.assertEqual(
            expected,
            record["arguments_sha256"],
        )

    def test_002_runtime_returns_argument_digest(self):
        runtime = self.build_runtime()
        result = runtime.process(self.raw)

        expected = self.parser.arguments_sha256(
            self.arguments
        )

        self.assertEqual(result["status"], "approval_required")
        self.assertEqual(
            result["arguments_sha256"],
            expected,
        )

    def test_003_adapter_rejects_digest_mismatch(self):
        ledger = self.build_ledger()
        runtime = self.build_runtime()

        original_process = runtime.process

        def corrupted_process(raw_output):
            result = original_process(raw_output)
            result["arguments_sha256"] = "0" * 64
            return result

        runtime.process = corrupted_process

        adapter = ApprovalRuntimeAdapter(
            tool_runtime=runtime,
            approval_ledger=ledger,
            requester_id="local_test_operator",
        )

        result = adapter.process(
            self.raw,
            idempotency_key="integrity-003",
        )

        self.assertEqual(
            result["status"],
            "approval_request_not_persisted",
        )
        self.assertEqual(
            result["reason_code"],
            "arguments_digest_mismatch",
        )
        self.assertFalse(result["approval_recorded"])
        self.assertEqual(ledger.list_pending(), [])

    def test_004_policy_argument_mutation_fails_closed(self):
        runtime = self.build_runtime(MutatingPolicy())
        result = runtime.process(self.raw)

        self.assertEqual(
            result["status"],
            "policy_engine_error",
        )
        self.assertEqual(
            result["reason_code"],
            "policy_mutated_arguments",
        )
        self.assertFalse(result["executed"])

    def test_005_nonfinite_argument_rejected_by_digest(self):
        with self.assertRaises(ToolCallParseError):
            self.parser.arguments_sha256({
                "value": float("inf")
            })


if __name__ == "__main__":
    unittest.main(verbosity=2)
