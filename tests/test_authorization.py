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

from authorization import (
    AuthorizationEngine,
    AuthorizationConfigError
)


class AuthorizationTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.engine = AuthorizationEngine()

    # --------------------------------------------------------
    # Server tests
    # --------------------------------------------------------

    def test_authorized_server(self):

        result = self.engine.authorize_server(
            "demo-linux-01"
        )

        self.assertTrue(result.allowed)

    def test_second_authorized_server(self):

        result = self.engine.authorize_server(
            "demo-openstack-01"
        )

        self.assertTrue(result.allowed)

    def test_unauthorized_server(self):

        result = self.engine.authorize_server(
            "production-server-01"
        )

        self.assertFalse(result.allowed)

        self.assertEqual(
            result.reason_code,
            "SERVER_NOT_ALLOWLISTED"
        )

    def test_empty_server_id(self):

        result = self.engine.authorize_server("")

        self.assertFalse(result.allowed)

    def test_none_server_id(self):

        result = self.engine.authorize_server(None)

        self.assertFalse(result.allowed)

    def test_server_path_injection(self):

        result = self.engine.authorize_server(
            "../demo-linux-01"
        )

        self.assertFalse(result.allowed)

    def test_server_case_sensitive(self):

        result = self.engine.authorize_server(
            "DEMO-LINUX-01"
        )

        self.assertFalse(result.allowed)

    # --------------------------------------------------------
    # Hostname tests
    # --------------------------------------------------------

    def test_authorized_hostname(self):

        result = self.engine.authorize_network_target(
            "loghub-lab.invalid"
        )

        self.assertTrue(result.allowed)

    def test_hostname_case_normalization(self):

        result = self.engine.authorize_network_target(
            "LOGHUB-LAB.INVALID"
        )

        self.assertTrue(result.allowed)

        self.assertEqual(
            result.normalized_value,
            "loghub-lab.invalid"
        )

    def test_unauthorized_hostname(self):

        result = self.engine.authorize_network_target(
            "example.com"
        )

        self.assertFalse(result.allowed)

    def test_subdomain_not_inherited(self):

        result = self.engine.authorize_network_target(
            "sub.loghub-lab.invalid"
        )

        self.assertFalse(result.allowed)

    def test_hostname_suffix_attack(self):

        result = self.engine.authorize_network_target(
            "loghub-lab.invalid.example.com"
        )

        self.assertFalse(result.allowed)

    def test_trailing_dot_rejected(self):

        result = self.engine.authorize_network_target(
            "loghub-lab.invalid."
        )

        self.assertFalse(result.allowed)

    def test_unicode_hostname_rejected(self):

        result = self.engine.authorize_network_target(
            "测试.invalid"
        )

        self.assertFalse(result.allowed)

    # --------------------------------------------------------
    # IPv4 tests
    # --------------------------------------------------------

    def test_authorized_ipv4(self):

        result = self.engine.authorize_network_target(
            "192.0.2.10"
        )

        self.assertTrue(result.allowed)

    def test_second_authorized_ipv4(self):

        result = self.engine.authorize_network_target(
            "198.51.100.20"
        )

        self.assertTrue(result.allowed)

    def test_unlisted_ipv4(self):

        result = self.engine.authorize_network_target(
            "203.0.113.10"
        )

        self.assertFalse(result.allowed)

        self.assertEqual(
            result.reason_code,
            "TARGET_NOT_ALLOWLISTED"
        )

    def test_private_ipv4_not_allowlisted(self):

        result = self.engine.authorize_network_target(
            "192.168.1.1"
        )

        self.assertFalse(result.allowed)

    def test_malformed_ipv4(self):

        result = self.engine.authorize_network_target(
            "192.0.2.999"
        )

        self.assertFalse(result.allowed)

        self.assertEqual(
            result.reason_code,
            "INVALID_IP_ADDRESS"
        )

    def test_ipv6_rejected(self):

        result = self.engine.authorize_network_target(
            "2001:db8::1"
        )

        self.assertFalse(result.allowed)

        self.assertEqual(
            result.reason_code,
            "IPV6_NOT_SUPPORTED"
        )

    # --------------------------------------------------------
    # Malicious or malformed target tests
    # --------------------------------------------------------

    def test_url_rejected(self):

        result = self.engine.authorize_network_target(
            "https://loghub-lab.invalid"
        )

        self.assertFalse(result.allowed)

        self.assertEqual(
            result.reason_code,
            "URL_SYNTAX_NOT_ALLOWED"
        )

    def test_path_rejected(self):

        result = self.engine.authorize_network_target(
            "loghub-lab.invalid/admin"
        )

        self.assertFalse(result.allowed)

    def test_port_syntax_rejected(self):

        result = self.engine.authorize_network_target(
            "loghub-lab.invalid:8080"
        )

        self.assertFalse(result.allowed)

        self.assertEqual(
            result.reason_code,
            "PORT_OR_IPV6_NOT_ALLOWED"
        )

    def test_wildcard_rejected(self):

        result = self.engine.authorize_network_target(
            "*.invalid"
        )

        self.assertFalse(result.allowed)

        self.assertEqual(
            result.reason_code,
            "WILDCARD_NOT_ALLOWED"
        )

    def test_empty_target(self):

        result = self.engine.authorize_network_target("")

        self.assertFalse(result.allowed)

    def test_none_target(self):

        result = self.engine.authorize_network_target(None)

        self.assertFalse(result.allowed)

    def test_whitespace_rejected(self):

        result = self.engine.authorize_network_target(
            " loghub-lab.invalid"
        )

        self.assertFalse(result.allowed)

    # --------------------------------------------------------
    # Execution safety tests
    # --------------------------------------------------------

    def test_default_deny(self):

        self.assertEqual(
            self.engine.default_decision,
            "deny"
        )

    def test_dns_disabled(self):

        self.assertFalse(
            self.engine.dns_resolution_enabled
        )

    def test_network_execution_disabled(self):

        self.assertFalse(
            self.engine.network_execution_enabled
        )

    def test_decision_serialization(self):

        result = self.engine.authorize_server(
            "demo-linux-01"
        )

        data = result.to_dict()

        self.assertTrue(data["allowed"])

        self.assertEqual(
            data["reason_code"],
            "SERVER_ALLOWED"
        )

    # --------------------------------------------------------
    # Fail-closed configuration tests
    # --------------------------------------------------------

    def test_allow_mode_configuration_rejected(self):

        config_path = (
            ROOT / "config" /
            "itops_authorization_v1.json"
        )

        config = json.loads(
            config_path.read_text(encoding="utf-8-sig")
        )

        config["default_decision"] = "allow"

        with tempfile.TemporaryDirectory() as temp:

            path = Path(temp) / "invalid.json"

            path.write_text(
                json.dumps(config),
                encoding="utf-8"
            )

            with self.assertRaises(
                AuthorizationConfigError
            ):

                AuthorizationEngine(path)

    def test_real_network_execution_configuration_rejected(self):

        config_path = (
            ROOT / "config" /
            "itops_authorization_v1.json"
        )

        config = json.loads(
            config_path.read_text(encoding="utf-8-sig")
        )

        config["network_access"][
            "network_execution_enabled"
        ] = True

        with tempfile.TemporaryDirectory() as temp:

            path = Path(temp) / "invalid.json"

            path.write_text(
                json.dumps(config),
                encoding="utf-8"
            )

            with self.assertRaises(
                AuthorizationConfigError
            ):

                AuthorizationEngine(path)


if __name__ == "__main__":

    unittest.main(verbosity=2)
