import sys
import unittest
from pathlib import Path

ITOPS_DIR = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "itops"
)

sys.path.insert(0, str(ITOPS_DIR))

from policy_engine import PolicyEngine


class FakeSecurityGate:

    def __init__(
        self,
        allowed=True,
        reason_code="authorized",
        message="Authorized",
        raise_error=False,
    ):
        self.allowed = allowed
        self.reason_code = reason_code
        self.message = message
        self.raise_error = raise_error
        self.calls = []

    def check(
        self,
        tool_name,
        principal_id,
        server_id=None,
        target=None,
    ):
        self.calls.append({
            "tool_name": tool_name,
            "principal_id": principal_id,
            "server_id": server_id,
            "target": target,
        })

        if self.raise_error:
            raise RuntimeError("Simulated gate failure")

        return {
            "allowed": self.allowed,
            "reason_code": self.reason_code,
            "message": self.message,
        }


class PolicyEngineTests(unittest.TestCase):

    def setUp(self):
        self.gate = FakeSecurityGate()

        self.engine = PolicyEngine(
            security_gate=self.gate
        )

        self.principal = "test-user-001"

    def evaluate(self, tool, arguments):
        return self.engine.evaluate(
            tool_name=tool,
            arguments=arguments,
            principal_id=self.principal,
        )

    def test_001_registry_contains_eight_tools(self):
        self.assertEqual(len(self.engine.tools), 8)

    def test_002_valid_search_logs_allowed(self):
        result = self.evaluate(
            "search_logs",
            {
                "source": "Linux",
                "query": "authentication failure",
            },
        )

        self.assertTrue(result.allowed)
        self.assertEqual(result.status, "allowed")

    def test_003_valid_get_log_event_allowed(self):
        result = self.evaluate(
            "get_log_event",
            {
                "source": "Linux",
                "line_id": 4,
            },
        )

        self.assertTrue(result.allowed)

    def test_004_valid_get_runbook_allowed(self):
        result = self.evaluate(
            "get_runbook",
            {
                "platform": "linux",
                "issue_type": "disk_usage_high",
            },
        )

        self.assertTrue(result.allowed)

    def test_005_unknown_tool_rejected(self):
        result = self.evaluate(
            "execute_shell",
            {},
        )

        self.assertFalse(result.allowed)
        self.assertEqual(
            result.reason_code,
            "unknown_tool",
        )

    def test_006_non_object_arguments_rejected(self):
        result = self.evaluate(
            "search_logs",
            ["Linux", "error"],
        )

        self.assertFalse(result.allowed)
        self.assertEqual(
            result.reason_code,
            "invalid_parameters",
        )

    def test_007_missing_required_parameter_rejected(self):
        result = self.evaluate(
            "search_logs",
            {"source": "Linux"},
        )

        self.assertFalse(result.allowed)
        self.assertEqual(
            result.reason_code,
            "invalid_parameters",
        )

    def test_008_invalid_enum_rejected(self):
        result = self.evaluate(
            "search_logs",
            {
                "source": "Windows",
                "query": "error",
            },
        )

        self.assertFalse(result.allowed)

    def test_009_unknown_property_rejected(self):
        result = self.evaluate(
            "search_logs",
            {
                "source": "Linux",
                "query": "error",
                "shell": "whoami",
            },
        )

        self.assertFalse(result.allowed)

    def test_010_invalid_principal_rejected(self):
        result = self.engine.evaluate(
            "search_logs",
            {
                "source": "Linux",
                "query": "error",
            },
            "",
        )

        self.assertFalse(result.allowed)
        self.assertEqual(
            result.reason_code,
            "invalid_principal",
        )

    def test_011_authorized_server_allowed(self):
        result = self.evaluate(
            "get_server_status",
            {
                "server_id": "demo-linux-01",
                "components": ["cpu", "memory"],
            },
        )

        self.assertTrue(result.allowed)
        self.assertEqual(
            result.reason_code,
            "security_gate_passed",
        )

        self.assertEqual(len(self.gate.calls), 1)

        self.assertEqual(
            self.gate.calls[0]["server_id"],
            "demo-linux-01",
        )

    def test_012_unauthorized_server_denied(self):
        self.gate.allowed = False
        self.gate.reason_code = "server_not_allowlisted"

        result = self.evaluate(
            "get_server_status",
            {
                "server_id": "unauthorized-server",
            },
        )

        self.assertFalse(result.allowed)
        self.assertEqual(
            result.reason_code,
            "server_not_allowlisted",
        )

    def test_013_gate_exception_fails_closed(self):
        self.gate.raise_error = True

        result = self.evaluate(
            "get_server_status",
            {
                "server_id": "demo-linux-01",
            },
        )

        self.assertFalse(result.allowed)
        self.assertEqual(
            result.reason_code,
            "security_gate_error",
        )

    def test_014_invalid_parameters_do_not_call_gate(self):
        result = self.evaluate(
            "get_server_status",
            {
                "server_id": "",
            },
        )

        self.assertFalse(result.allowed)
        self.assertEqual(len(self.gate.calls), 0)

    def test_015_network_execution_disabled(self):
        result = self.evaluate(
            "run_network_diagnostic",
            {
                "target": "loghub-lab.invalid",
                "test_type": "ping",
            },
        )

        self.assertFalse(result.allowed)
        self.assertEqual(
            result.reason_code,
            "network_execution_disabled",
        )

        self.assertEqual(len(self.gate.calls), 0)

    def test_016_alert_access_control_default_deny(self):
        result = self.evaluate(
            "get_alert_details",
            {
                "alert_id": "alert-001",
            },
        )

        self.assertFalse(result.allowed)
        self.assertEqual(
            result.reason_code,
            "access_control_unavailable",
        )

    def test_017_create_ticket_requires_approval(self):
        result = self.evaluate(
            "create_ticket",
            {
                "title": "Test incident",
                "description": "Synthetic incident test",
                "severity": "low",
                "category": "linux",
                "evidence_refs": ["EVIDENCE-001"],
            },
        )

        self.assertFalse(result.allowed)
        self.assertEqual(
            result.status,
            "approval_required",
        )

        self.assertTrue(result.approval_required)

    def test_018_update_ticket_requires_approval(self):
        result = self.evaluate(
            "update_ticket",
            {
                "ticket_id": "INC-001",
                "status": "in_progress",
            },
        )

        self.assertFalse(result.allowed)
        self.assertEqual(
            result.status,
            "approval_required",
        )

    def test_019_write_request_cannot_self_approve(self):
        result = self.evaluate(
            "create_ticket",
            {
                "title": "Test incident",
                "description": "Synthetic incident test",
                "severity": "low",
                "category": "linux",
                "evidence_refs": ["EVIDENCE-001"],
                "approved": True,
            },
        )

        self.assertFalse(result.allowed)
        self.assertEqual(
            result.reason_code,
            "invalid_parameters",
        )

    def test_020_missing_ticket_evidence_rejected(self):
        result = self.evaluate(
            "create_ticket",
            {
                "title": "Test incident",
                "description": "Synthetic incident test",
                "severity": "low",
                "category": "linux",
                "evidence_refs": [],
            },
        )

        self.assertFalse(result.allowed)
        self.assertEqual(
            result.reason_code,
            "invalid_parameters",
        )

    def test_021_write_request_does_not_call_gate(self):
        self.evaluate(
            "create_ticket",
            {
                "title": "Test incident",
                "description": "Synthetic incident test",
                "severity": "low",
                "category": "linux",
                "evidence_refs": ["EVIDENCE-001"],
            },
        )

        self.assertEqual(len(self.gate.calls), 0)

    def test_022_decision_serialization(self):
        result = self.evaluate(
            "search_logs",
            {
                "source": "Linux",
                "query": "error",
            },
        )

        data = result.to_dict()

        self.assertIsInstance(data, dict)
        self.assertIn("allowed", data)
        self.assertIn("reason_code", data)
        self.assertIn("execution_mode", data)
        self.assertIn("validation_errors", data)

    def test_023_invalid_network_parameters_rejected(self):
        result = self.evaluate(
            "run_network_diagnostic",
            {
                "target": "loghub-lab.invalid",
                "test_type": "invalid_operation",
            },
        )

        self.assertFalse(result.allowed)
        self.assertEqual(
            result.reason_code,
            "invalid_parameters",
        )

    def test_024_security_gate_receives_principal(self):
        self.evaluate(
            "get_server_status",
            {
                "server_id": "demo-linux-01",
            },
        )

        self.assertEqual(
            self.gate.calls[0]["principal_id"],
            self.principal,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
