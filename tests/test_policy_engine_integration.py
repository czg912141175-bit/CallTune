import sys
import json
import unittest
from pathlib import Path

ITOPS_DIR = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "itops"
)

sys.path.insert(0, str(ITOPS_DIR))

from policy_engine import PolicyEngine


class PolicyEngineRealIntegrationTests(unittest.TestCase):

    def setUp(self):
        # 使用真实 AuthorizationEngine、
        # RateLimiter 和 SecurityGate
        self.engine = PolicyEngine()
        self.principal = "integration-user-001"

    def evaluate(self, tool, arguments, principal=None):
        return self.engine.evaluate(
            tool_name=tool,
            arguments=arguments,
            principal_id=principal or self.principal,
        )

    def valid_server_request(self):
        return {
            "server_id": "demo-linux-01",
            "components": ["cpu", "memory"],
        }

    def test_001_real_modules_initialized(self):
        self.assertIsNotNone(self.engine.security_gate)
        self.assertEqual(len(self.engine.tools), 8)

    def test_002_authorized_server_passes_real_gate(self):
        result = self.evaluate(
            "get_server_status",
            self.valid_server_request(),
        )

        self.assertTrue(result.allowed)
        self.assertEqual(result.status, "allowed")
        self.assertEqual(
            result.reason_code,
            "security_gate_passed",
        )

    def test_003_second_authorized_server_passes(self):
        result = self.evaluate(
            "get_server_status",
            {"server_id": "demo-openstack-01"},
        )

        self.assertTrue(result.allowed)

    def test_004_unauthorized_server_denied(self):
        result = self.evaluate(
            "get_server_status",
            {"server_id": "unauthorized-server"},
        )

        self.assertFalse(result.allowed)
        self.assertEqual(result.status, "denied")

    def test_005_invalid_server_parameters_rejected(self):
        result = self.evaluate(
            "get_server_status",
            {"server_id": ""},
        )

        self.assertFalse(result.allowed)
        self.assertEqual(
            result.reason_code,
            "invalid_parameters",
        )

    def test_006_unauthorized_requests_do_not_consume_quota(self):
        for _ in range(25):
            result = self.evaluate(
                "get_server_status",
                {"server_id": "unauthorized-server"},
            )
            self.assertFalse(result.allowed)

        # 未授权请求不能消耗合法用户的限流额度
        result = self.evaluate(
            "get_server_status",
            self.valid_server_request(),
        )

        self.assertTrue(result.allowed)

    def test_007_invalid_parameters_do_not_consume_quota(self):
        for _ in range(25):
            result = self.evaluate(
                "get_server_status",
                {"server_id": ""},
            )
            self.assertFalse(result.allowed)

        result = self.evaluate(
            "get_server_status",
            self.valid_server_request(),
        )

        self.assertTrue(result.allowed)

    def test_008_real_rate_limit_enforced(self):
        # 默认策略：每用户每工具 20 次 / 60 秒
        for index in range(20):
            result = self.evaluate(
                "get_server_status",
                self.valid_server_request(),
            )

            self.assertTrue(
                result.allowed,
                f"Request {index + 1} unexpectedly denied: "
                f"{result.reason_code}",
            )

        result = self.evaluate(
            "get_server_status",
            self.valid_server_request(),
        )

        self.assertFalse(result.allowed)
        self.assertEqual(result.status, "denied")

        print(
            "\nRate-limit rejection reason:",
            result.reason_code,
        )

    def test_009_principal_quota_isolation(self):
        principal_a = "integration-user-A"
        principal_b = "integration-user-B"

        for _ in range(20):
            result = self.evaluate(
                "get_server_status",
                self.valid_server_request(),
                principal_a,
            )
            self.assertTrue(result.allowed)

        # A 达到上限，不应影响 B
        result = self.evaluate(
            "get_server_status",
            self.valid_server_request(),
            principal_b,
        )

        self.assertTrue(result.allowed)

    def test_010_network_execution_remains_disabled(self):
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

    def test_011_invalid_network_parameters_rejected_first(self):
        result = self.evaluate(
            "run_network_diagnostic",
            {
                "target": "loghub-lab.invalid",
                "test_type": "invalid",
            },
        )

        self.assertFalse(result.allowed)
        self.assertEqual(
            result.reason_code,
            "invalid_parameters",
        )

    def test_012_alert_access_control_default_deny(self):
        result = self.evaluate(
            "get_alert_details",
            {"alert_id": "synthetic-alert-001"},
        )

        self.assertFalse(result.allowed)
        self.assertEqual(
            result.reason_code,
            "access_control_unavailable",
        )

    def test_013_create_ticket_requires_approval(self):
        result = self.evaluate(
            "create_ticket",
            {
                "title": "Synthetic integration test",
                "description": "No real incident created",
                "severity": "low",
                "category": "linux",
                "evidence_refs": ["TEST-EVIDENCE-001"],
            },
        )

        self.assertFalse(result.allowed)
        self.assertEqual(
            result.status,
            "approval_required",
        )
        self.assertTrue(result.approval_required)

    def test_014_update_ticket_requires_approval(self):
        result = self.evaluate(
            "update_ticket",
            {
                "ticket_id": "SYNTHETIC-INC-001",
                "status": "in_progress",
            },
        )

        self.assertFalse(result.allowed)
        self.assertEqual(
            result.status,
            "approval_required",
        )

    def test_015_read_only_search_allowed(self):
        result = self.evaluate(
            "search_logs",
            {
                "source": "Linux",
                "query": "authentication failure",
            },
        )

        self.assertTrue(result.allowed)

    def test_016_log_event_retrieval_allowed(self):
        result = self.evaluate(
            "get_log_event",
            {
                "source": "Linux",
                "line_id": 4,
            },
        )

        self.assertTrue(result.allowed)

    def test_017_runbook_retrieval_allowed(self):
        result = self.evaluate(
            "get_runbook",
            {
                "platform": "linux",
                "issue_type": "disk_usage_high",
            },
        )

        self.assertTrue(result.allowed)

    def test_018_unknown_tool_rejected(self):
        result = self.evaluate(
            "arbitrary_shell",
            {},
        )

        self.assertFalse(result.allowed)
        self.assertEqual(
            result.reason_code,
            "unknown_tool",
        )

    def test_019_invalid_principal_rejected(self):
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

    def test_020_decision_json_serializable(self):
        result = self.evaluate(
            "get_server_status",
            self.valid_server_request(),
        )

        serialized = json.dumps(
            result.to_dict(),
            ensure_ascii=False,
        )

        restored = json.loads(serialized)

        self.assertEqual(
            restored["allowed"],
            result.allowed,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
