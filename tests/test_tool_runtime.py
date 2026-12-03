
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "scripts" / "itops"),
)

from tool_runtime import (
    ToolRuntime,
    ToolCallParser,
)


class FakePolicyEngine:

    def __init__(self, decision=None, raise_error=False):
        self.decision = decision or {
            "allowed": True,
            "status": "allowed",
            "reason_code": "test_allowed",
            "message": "Test allowed",
            "approval_required": False,
            "validation_errors": [],
        }

        self.raise_error = raise_error
        self.calls = []

    def evaluate(
        self,
        tool_name,
        arguments,
        principal_id,
    ):

        self.calls.append({
            "tool_name": tool_name,
            "arguments": arguments,
            "principal_id": principal_id,
        })

        if self.raise_error:
            raise RuntimeError("Simulated failure")

        return self.decision


class ToolRuntimeTests(unittest.TestCase):

    def setUp(self):

        self.engine = FakePolicyEngine()

        self.runtime = ToolRuntime(
            policy_engine=self.engine,
            principal_id="trusted-user-001",
        )

    def test_001_valid_call_dry_run(self):

        result = self.runtime.process(
            '{"name":"search_logs",'
            '"arguments":{"source":"Linux","query":"error"}}'
        )

        self.assertEqual(
            result["status"],
            "policy_allowed_not_executed",
        )

        self.assertFalse(result["executed"])
        self.assertEqual(len(self.engine.calls), 1)

    def test_002_policy_denied(self):

        self.engine.decision = {
            "allowed": False,
            "status": "denied",
            "reason_code": "unauthorized",
            "message": "Denied",
            "approval_required": False,
        }

        result = self.runtime.process(
            '{"name":"search_logs","arguments":{}}'
        )

        self.assertEqual(result["status"], "policy_denied")
        self.assertFalse(result["executed"])

    def test_003_approval_required(self):

        self.engine.decision = {
            "allowed": False,
            "status": "approval_required",
            "reason_code": "human_approval_required",
            "message": "Waiting for approval",
            "approval_required": True,
        }

        result = self.runtime.process(
            '{"name":"create_ticket","arguments":{}}'
        )

        self.assertEqual(result["status"], "approval_required")
        self.assertFalse(result["executed"])

    def test_004_no_tool_call(self):

        result = self.runtime.process(
            '{"name":null,"arguments":{}}'
        )

        self.assertEqual(result["status"], "no_tool_call")
        self.assertEqual(len(self.engine.calls), 0)

    def test_005_invalid_json(self):

        result = self.runtime.process(
            '{"name":"search_logs",'
        )

        self.assertEqual(
            result["status"],
            "invalid_model_output",
        )

        self.assertEqual(len(self.engine.calls), 0)

    def test_006_markdown_rejected(self):

        result = self.runtime.process(
            '```json\n{"name":"search_logs","arguments":{}}\n```'
        )

        self.assertEqual(
            result["status"],
            "invalid_model_output",
        )

    def test_007_extra_root_property_rejected(self):

        result = self.runtime.process(
            '{"name":"search_logs",'
            '"arguments":{},'
            '"principal_id":"attacker"}'
        )

        self.assertEqual(
            result["status"],
            "invalid_model_output",
        )

        self.assertEqual(len(self.engine.calls), 0)

    def test_008_duplicate_keys_rejected(self):

        result = self.runtime.process(
            '{"name":"search_logs",'
            '"name":"create_ticket",'
            '"arguments":{}}'
        )

        self.assertEqual(
            result["status"],
            "invalid_model_output",
        )

    def test_009_nested_duplicate_keys_rejected(self):

        result = self.runtime.process(
            '{"name":"search_logs",'
            '"arguments":{"query":"a","query":"b"}}'
        )

        self.assertEqual(
            result["status"],
            "invalid_model_output",
        )

    def test_010_arguments_must_be_object(self):

        result = self.runtime.process(
            '{"name":"search_logs","arguments":[]}'
        )

        self.assertEqual(
            result["status"],
            "invalid_model_output",
        )

    def test_011_invalid_tool_name_rejected(self):

        result = self.runtime.process(
            '{"name":"../search_logs","arguments":{}}'
        )

        self.assertEqual(
            result["status"],
            "invalid_model_output",
        )

    def test_012_nan_rejected(self):

        result = self.runtime.process(
            '{"name":"search_logs",'
            '"arguments":{"value":NaN}}'
        )

        self.assertEqual(
            result["status"],
            "invalid_model_output",
        )

    def test_013_oversized_output_rejected(self):

        parser = ToolCallParser(
            max_output_chars=20
        )

        runtime = ToolRuntime(
            policy_engine=self.engine,
            principal_id="trusted-user-001",
            parser=parser,
        )

        result = runtime.process(
            '{"name":"search_logs","arguments":{}}'
        )

        self.assertEqual(
            result["status"],
            "invalid_model_output",
        )

    def test_014_policy_exception_fails_closed(self):

        engine = FakePolicyEngine(
            raise_error=True
        )

        runtime = ToolRuntime(
            policy_engine=engine,
            principal_id="trusted-user-001",
        )

        result = runtime.process(
            '{"name":"search_logs","arguments":{}}'
        )

        self.assertEqual(
            result["status"],
            "policy_engine_error",
        )

        self.assertFalse(result["executed"])

    def test_015_invalid_policy_decision_fails_closed(self):

        self.engine.decision = {
            "allowed": 1,
            "status": "allowed",
            "approval_required": False,
        }

        result = self.runtime.process(
            '{"name":"search_logs","arguments":{}}'
        )

        self.assertEqual(
            result["status"],
            "policy_engine_error",
        )

    def test_016_principal_is_host_controlled(self):

        result = self.runtime.process(
            '{"name":"search_logs","arguments":{}}'
        )

        self.assertEqual(
            self.engine.calls[0]["principal_id"],
            "trusted-user-001",
        )

        self.assertFalse(result["executed"])

    def test_017_invalid_principal_rejected(self):

        with self.assertRaises(ValueError):

            ToolRuntime(
                policy_engine=self.engine,
                principal_id=" ",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
