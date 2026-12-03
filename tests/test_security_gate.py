import json
import tempfile
import unittest

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "scripts" / "itops")
)

from authorization import AuthorizationEngine
from rate_limiter import RateLimiter
from security_gate import SecurityGate


class CountingRateLimiter:

    def __init__(self):
        self.calls = 0

    def check_and_consume(self, **kwargs):
        self.calls += 1

        raise AssertionError(
            "Rate limiter must not be called after authorization denial"
        )


class SecurityGateIntegrationTests(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()

        self.config_path = (
            ROOT
            / "config"
            / "itops_rate_limits_v1.json"
        )

        self.authorization = AuthorizationEngine()

        self.counter = 0

        self.gate = self.make_gate()

    def tearDown(self):

        self.temp.cleanup()

    # --------------------------------------------------------
    # Test helper
    # --------------------------------------------------------

    def make_gate(self, overrides=None):

        config = json.loads(
            self.config_path.read_text(
                encoding="utf-8-sig"
            )
        )

        if overrides:

            for name, values in overrides.items():

                config["limits"][name].update(
                    values
                )

        self.counter += 1

        path = (
            Path(self.temp.name)
            / f"rate_config_{self.counter}.json"
        )

        path.write_text(
            json.dumps(config),
            encoding="utf-8"
        )

        limiter = RateLimiter(
            config_path=path
        )

        return SecurityGate(
            authorization_engine=self.authorization,
            rate_limiter=limiter,
        )

    # --------------------------------------------------------
    # 1. Server authorization
    # --------------------------------------------------------

    def test_001_authorized_server_allowed(self):

        result = self.gate.check(
            tool_name="get_server_status",
            principal_id="operator-01",
            server_id="demo-linux-01",
        )

        self.assertTrue(result.allowed)

        self.assertEqual(
            result.stage,
            "complete"
        )

    def test_002_unauthorized_server_denied(self):

        result = self.gate.check(
            tool_name="get_server_status",
            principal_id="operator-01",
            server_id="demo-linux-99",
        )

        self.assertFalse(result.allowed)

        self.assertEqual(
            result.stage,
            "authorization"
        )

        self.assertIsNone(
            result.rate_limit
        )

    def test_003_server_rate_limit_after_authorization(self):

        gate = self.make_gate({
            "per_principal_tool": {
                "max_calls": 1
            }
        })

        first = gate.check(
            "get_server_status",
            "operator-01",
            server_id="demo-linux-01"
        )

        second = gate.check(
            "get_server_status",
            "operator-01",
            server_id="demo-linux-01"
        )

        self.assertTrue(first.allowed)

        self.assertFalse(second.allowed)

        self.assertEqual(
            second.stage,
            "rate_limit"
        )

    # --------------------------------------------------------
    # 2. Network authorization
    # --------------------------------------------------------

    def test_004_authorized_network_target_allowed(self):

        result = self.gate.check(
            tool_name="run_network_diagnostic",
            principal_id="operator-01",
            target="192.0.2.10",
        )

        self.assertTrue(result.allowed)

        self.assertEqual(
            result.stage,
            "complete"
        )

    def test_005_authorized_hostname_allowed(self):

        result = self.gate.check(
            tool_name="run_network_diagnostic",
            principal_id="operator-01",
            target="LOGHUB-LAB.INVALID",
        )

        self.assertTrue(result.allowed)

    def test_006_unauthorized_network_target_denied(self):

        result = self.gate.check(
            tool_name="run_network_diagnostic",
            principal_id="operator-01",
            target="203.0.113.99",
        )

        self.assertFalse(result.allowed)

        self.assertEqual(
            result.stage,
            "authorization"
        )

        self.assertIsNone(
            result.rate_limit
        )

    def test_007_malformed_network_target_denied(self):

        result = self.gate.check(
            "run_network_diagnostic",
            "operator-01",
            target="https://example.com"
        )

        self.assertFalse(result.allowed)

        self.assertEqual(
            result.stage,
            "authorization"
        )

    def test_008_missing_network_target_denied(self):

        result = self.gate.check(
            "run_network_diagnostic",
            "operator-01",
        )

        self.assertFalse(result.allowed)

        self.assertEqual(
            result.stage,
            "authorization"
        )

    # --------------------------------------------------------
    # 3. Authorization must precede rate limiting
    # --------------------------------------------------------

    def test_009_unauthorized_server_never_calls_limiter(self):

        spy = CountingRateLimiter()

        gate = SecurityGate(
            authorization_engine=self.authorization,
            rate_limiter=spy
        )

        result = gate.check(
            "get_server_status",
            "operator-01",
            server_id="unauthorized-server"
        )

        self.assertFalse(result.allowed)

        self.assertEqual(
            spy.calls,
            0
        )

    def test_010_unauthorized_network_never_calls_limiter(self):

        spy = CountingRateLimiter()

        gate = SecurityGate(
            authorization_engine=self.authorization,
            rate_limiter=spy
        )

        result = gate.check(
            "run_network_diagnostic",
            "operator-01",
            target="203.0.113.99"
        )

        self.assertFalse(result.allowed)

        self.assertEqual(
            spy.calls,
            0
        )

    def test_011_unauthorized_server_does_not_consume_quota(self):

        gate = self.make_gate({
            "per_principal_tool": {
                "max_calls": 1
            }
        })

        denied = gate.check(
            "get_server_status",
            "operator-01",
            server_id="unauthorized-server"
        )

        accepted = gate.check(
            "get_server_status",
            "operator-01",
            server_id="demo-linux-01"
        )

        self.assertFalse(denied.allowed)

        self.assertTrue(accepted.allowed)

    def test_012_unauthorized_network_does_not_consume_quota(self):

        gate = self.make_gate({
            "network_per_principal": {
                "max_calls": 1
            }
        })

        denied = gate.check(
            "run_network_diagnostic",
            "operator-01",
            target="203.0.113.99"
        )

        accepted = gate.check(
            "run_network_diagnostic",
            "operator-01",
            target="192.0.2.10"
        )

        self.assertFalse(denied.allowed)

        self.assertTrue(accepted.allowed)

    # --------------------------------------------------------
    # 4. Network rate limit integration
    # --------------------------------------------------------

    def test_013_network_per_principal_limit(self):

        gate = self.make_gate({
            "network_per_principal": {
                "max_calls": 1
            }
        })

        first = gate.check(
            "run_network_diagnostic",
            "operator-01",
            target="192.0.2.10"
        )

        second = gate.check(
            "run_network_diagnostic",
            "operator-01",
            target="198.51.100.20"
        )

        self.assertTrue(first.allowed)

        self.assertFalse(second.allowed)

        self.assertEqual(
            second.rate_limit["limited_scope"],
            "network_per_principal"
        )

    def test_014_network_target_limit_across_principals(self):

        gate = self.make_gate({
            "network_per_target": {
                "max_calls": 1
            }
        })

        first = gate.check(
            "run_network_diagnostic",
            "operator-01",
            target="192.0.2.10"
        )

        second = gate.check(
            "run_network_diagnostic",
            "operator-02",
            target="192.0.2.10"
        )

        self.assertTrue(first.allowed)

        self.assertFalse(second.allowed)

        self.assertEqual(
            second.rate_limit["limited_scope"],
            "network_per_target"
        )

    def test_015_global_network_limit(self):

        gate = self.make_gate({
            "network_global": {
                "max_calls": 1
            }
        })

        first = gate.check(
            "run_network_diagnostic",
            "operator-01",
            target="192.0.2.10"
        )

        second = gate.check(
            "run_network_diagnostic",
            "operator-02",
            target="198.51.100.20"
        )

        self.assertTrue(first.allowed)

        self.assertFalse(second.allowed)

        self.assertEqual(
            second.rate_limit["limited_scope"],
            "network_global"
        )

    # --------------------------------------------------------
    # 5. Fail-closed routing and parameter checks
    # --------------------------------------------------------

    def test_016_unsupported_write_tool_rejected(self):

        result = self.gate.check(
            "create_ticket",
            "operator-01"
        )

        self.assertFalse(result.allowed)

        self.assertEqual(
            result.reason_code,
            "UNSUPPORTED_TOOL_SCOPE"
        )

        self.assertIsNone(
            result.rate_limit
        )

    def test_017_invalid_principal_rejected(self):

        result = self.gate.check(
            "get_server_status",
            "../admin",
            server_id="demo-linux-01"
        )

        self.assertFalse(result.allowed)

        self.assertEqual(
            result.stage,
            "rate_limit"
        )

        self.assertEqual(
            result.reason_code,
            "INVALID_PRINCIPAL"
        )

    def test_018_unexpected_network_target_rejected(self):

        result = self.gate.check(
            "get_server_status",
            "operator-01",
            server_id="demo-linux-01",
            target="192.0.2.10"
        )

        self.assertFalse(result.allowed)

        self.assertEqual(
            result.reason_code,
            "UNEXPECTED_TARGET"
        )

    def test_019_unexpected_server_id_rejected(self):

        result = self.gate.check(
            "run_network_diagnostic",
            "operator-01",
            server_id="demo-linux-01",
            target="192.0.2.10"
        )

        self.assertFalse(result.allowed)

        self.assertEqual(
            result.reason_code,
            "UNEXPECTED_SERVER_ID"
        )

    # --------------------------------------------------------
    # 6. Decision serialization
    # --------------------------------------------------------

    def test_020_security_decision_serialization(self):

        result = self.gate.check(
            "get_server_status",
            "operator-01",
            server_id="demo-linux-01"
        )

        data = result.to_dict()

        self.assertIn("allowed", data)

        self.assertIn("reason_code", data)

        self.assertIn("stage", data)

        self.assertIn("authorization", data)

        self.assertIn("rate_limit", data)

        self.assertTrue(data["allowed"])

        self.assertEqual(
            data["stage"],
            "complete"
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
