import json
import tempfile
import threading
import unittest

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "scripts" / "itops")
)

from rate_limiter import (
    RateLimiter,
    RateLimitConfigError
)


class FakeClock:

    def __init__(self):
        self.current = 1000.0

    def __call__(self):
        return self.current

    def advance(self, seconds):
        self.current += seconds


class RateLimiterTests(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()

        self.clock = FakeClock()

        self.config = {
            "config_version": "1.0",
            "environment": "local_test",
            "storage": "in_memory",
            "known_tools": [
                "search_logs",
                "get_log_event",
                "get_server_status",
                "run_network_diagnostic",
                "get_alert_details",
                "get_runbook",
                "create_ticket",
                "update_ticket"
            ],
            "limits": {
                "per_principal_tool": {
                    "max_calls": 20,
                    "window_seconds": 60
                },
                "network_per_principal": {
                    "max_calls": 5,
                    "window_seconds": 60
                },
                "network_per_target": {
                    "max_calls": 3,
                    "window_seconds": 60
                },
                "network_global": {
                    "max_calls": 10,
                    "window_seconds": 60
                }
            }
        }

        self.engine = self.make_engine()

    def tearDown(self):

        self.temp.cleanup()

    def make_engine(self, overrides=None):

        config = json.loads(
            json.dumps(self.config)
        )

        if overrides:

            for key, value in overrides.items():

                config["limits"][key].update(value)

        path = Path(self.temp.name) / "rate_config.json"

        path.write_text(
            json.dumps(config),
            encoding="utf-8"
        )

        return RateLimiter(
            path,
            clock=self.clock
        )

    # --------------------------------------------------------
    # Basic tests
    # --------------------------------------------------------

    def test_001_normal_request_allowed(self):

        result = self.engine.check_and_consume(
            "search_logs",
            "operator-01"
        )

        self.assertTrue(result.allowed)

    def test_002_unknown_tool_rejected(self):

        result = self.engine.check_and_consume(
            "arbitrary_tool",
            "operator-01"
        )

        self.assertFalse(result.allowed)

        self.assertEqual(
            result.reason_code,
            "UNKNOWN_TOOL"
        )

    def test_003_invalid_principal_rejected(self):

        result = self.engine.check_and_consume(
            "search_logs",
            "../admin"
        )

        self.assertFalse(result.allowed)

    # --------------------------------------------------------
    # Sliding window tests
    # --------------------------------------------------------

    def test_004_per_tool_limit(self):

        engine = self.make_engine({
            "per_principal_tool": {
                "max_calls": 2
            }
        })

        for _ in range(2):

            self.assertTrue(
                engine.check_and_consume(
                    "search_logs",
                    "operator-01"
                ).allowed
            )

        result = engine.check_and_consume(
            "search_logs",
            "operator-01"
        )

        self.assertFalse(result.allowed)

        self.assertEqual(
            result.reason_code,
            "RATE_LIMIT_EXCEEDED"
        )

    def test_005_window_expiration(self):

        engine = self.make_engine({
            "per_principal_tool": {
                "max_calls": 1
            }
        })

        self.assertTrue(
            engine.check_and_consume(
                "search_logs",
                "operator-01"
            ).allowed
        )

        self.clock.advance(61)

        self.assertTrue(
            engine.check_and_consume(
                "search_logs",
                "operator-01"
            ).allowed
        )

    def test_006_principal_isolation(self):

        engine = self.make_engine({
            "per_principal_tool": {
                "max_calls": 1
            }
        })

        self.assertTrue(
            engine.check_and_consume(
                "search_logs",
                "operator-01"
            ).allowed
        )

        self.assertTrue(
            engine.check_and_consume(
                "search_logs",
                "operator-02"
            ).allowed
        )

    def test_007_tool_isolation(self):

        engine = self.make_engine({
            "per_principal_tool": {
                "max_calls": 1
            }
        })

        self.assertTrue(
            engine.check_and_consume(
                "search_logs",
                "operator-01"
            ).allowed
        )

        self.assertTrue(
            engine.check_and_consume(
                "get_log_event",
                "operator-01"
            ).allowed
        )

    # --------------------------------------------------------
    # Network rate limits
    # --------------------------------------------------------

    def test_008_network_requires_target(self):

        result = self.engine.check_and_consume(
            "run_network_diagnostic",
            "operator-01"
        )

        self.assertFalse(result.allowed)

        self.assertEqual(
            result.reason_code,
            "INVALID_TARGET"
        )

    def test_009_network_per_principal_limit(self):

        engine = self.make_engine({
            "network_per_principal": {
                "max_calls": 2
            }
        })

        for target in [
            "192.0.2.10",
            "198.51.100.20"
        ]:

            self.assertTrue(
                engine.check_and_consume(
                    "run_network_diagnostic",
                    "operator-01",
                    target
                ).allowed
            )

        result = engine.check_and_consume(
            "run_network_diagnostic",
            "operator-01",
            "203.0.113.10"
        )

        self.assertFalse(result.allowed)

        self.assertEqual(
            result.limited_scope,
            "network_per_principal"
        )

    def test_010_target_limit_across_principals(self):

        engine = self.make_engine({
            "network_per_target": {
                "max_calls": 1
            }
        })

        self.assertTrue(
            engine.check_and_consume(
                "run_network_diagnostic",
                "operator-01",
                "192.0.2.10"
            ).allowed
        )

        result = engine.check_and_consume(
            "run_network_diagnostic",
            "operator-02",
            "192.0.2.10"
        )

        self.assertFalse(result.allowed)

        self.assertEqual(
            result.limited_scope,
            "network_per_target"
        )

    def test_011_global_network_limit(self):

        engine = self.make_engine({
            "network_global": {
                "max_calls": 2
            }
        })

        for principal, target in [
            ("operator-01", "192.0.2.10"),
            ("operator-02", "198.51.100.20")
        ]:

            self.assertTrue(
                engine.check_and_consume(
                    "run_network_diagnostic",
                    principal,
                    target
                ).allowed
            )

        result = engine.check_and_consume(
            "run_network_diagnostic",
            "operator-03",
            "203.0.113.10"
        )

        self.assertFalse(result.allowed)

        self.assertEqual(
            result.limited_scope,
            "network_global"
        )

    # --------------------------------------------------------
    # Target normalization and validation
    # --------------------------------------------------------

    def test_012_hostname_normalization(self):

        engine = self.make_engine({
            "network_per_target": {
                "max_calls": 1
            }
        })

        self.assertTrue(
            engine.check_and_consume(
                "run_network_diagnostic",
                "operator-01",
                "LOGHUB-LAB.INVALID"
            ).allowed
        )

        result = engine.check_and_consume(
            "run_network_diagnostic",
            "operator-02",
            "loghub-lab.invalid"
        )

        self.assertFalse(result.allowed)

        self.assertEqual(
            result.limited_scope,
            "network_per_target"
        )

    def test_013_malformed_target_rejected(self):

        for target in [
            "192.0.2.999",
            "https://example.com",
            "*.invalid",
            "example.com:8080",
            "测试.invalid"
        ]:

            result = self.engine.check_and_consume(
                "run_network_diagnostic",
                "operator-01",
                target
            )

            self.assertFalse(
                result.allowed,
                msg=f"Unexpected acceptance: {target}"
            )

    # --------------------------------------------------------
    # Atomic quota consumption
    # --------------------------------------------------------

    def test_014_denied_request_does_not_consume_other_quota(self):

        engine = self.make_engine({
            "network_per_principal": {
                "max_calls": 1
            },
            "network_per_target": {
                "max_calls": 1
            }
        })

        self.assertTrue(
            engine.check_and_consume(
                "run_network_diagnostic",
                "operator-01",
                "192.0.2.10"
            ).allowed
        )

        denied = engine.check_and_consume(
            "run_network_diagnostic",
            "operator-02",
            "192.0.2.10"
        )

        self.assertFalse(denied.allowed)

        # The rejected request must not consume
        # operator-02's principal quota.

        accepted = engine.check_and_consume(
            "run_network_diagnostic",
            "operator-02",
            "198.51.100.20"
        )

        self.assertTrue(accepted.allowed)

    def test_015_retry_after_is_positive(self):

        engine = self.make_engine({
            "per_principal_tool": {
                "max_calls": 1
            }
        })

        engine.check_and_consume(
            "search_logs",
            "operator-01"
        )

        result = engine.check_and_consume(
            "search_logs",
            "operator-01"
        )

        self.assertGreater(
            result.retry_after_seconds,
            0
        )

    # --------------------------------------------------------
    # Concurrency test
    # --------------------------------------------------------

    def test_016_concurrent_requests_are_atomic(self):

        engine = self.make_engine({
            "per_principal_tool": {
                "max_calls": 5
            }
        })

        results = []

        result_lock = threading.Lock()

        def worker():

            result = engine.check_and_consume(
                "search_logs",
                "operator-01"
            )

            with result_lock:
                results.append(result.allowed)

        threads = [
            threading.Thread(target=worker)
            for _ in range(20)
        ]

        for thread in threads:
            thread.start()

        for thread in threads:
            thread.join()

        self.assertEqual(
            sum(results),
            5
        )

    # --------------------------------------------------------
    # Fail-closed configuration tests
    # --------------------------------------------------------

    def test_017_invalid_storage_rejected(self):

        config = json.loads(
            json.dumps(self.config)
        )

        config["storage"] = "unrestricted"

        path = Path(self.temp.name) / "bad_storage.json"

        path.write_text(
            json.dumps(config),
            encoding="utf-8"
        )

        with self.assertRaises(
            RateLimitConfigError
        ):

            RateLimiter(path)

    def test_018_boolean_limit_rejected(self):

        config = json.loads(
            json.dumps(self.config)
        )

        config["limits"]["network_global"][
            "max_calls"
        ] = True

        path = Path(self.temp.name) / "bad_limit.json"

        path.write_text(
            json.dumps(config),
            encoding="utf-8"
        )

        with self.assertRaises(
            RateLimitConfigError
        ):

            RateLimiter(path)


if __name__ == "__main__":

    unittest.main(verbosity=2)
