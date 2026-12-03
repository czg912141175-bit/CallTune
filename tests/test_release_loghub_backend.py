import hashlib
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/itops"))

from execution_orchestrator import ExecutionOrchestrator
from policy_engine import PolicyEngine
from release_loghub_backend import RELEASE, ReleaseIntegrityError, ReleaseLogHubBackend, _index_dataset
from tool_runtime import ToolRuntime


class ReleaseBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = ReleaseLogHubBackend()
        runtime = ToolRuntime(PolicyEngine(), "local_test_operator")
        cls.chain = ExecutionOrchestrator(runtime, runtime.parser, cls.backend)

    def test_record_identity_and_returned_objects_are_isolated(self):
        args = {"source": "Linux", "line_id": 1}
        row = self.backend.execute("get_log_event", args)["result"]["record"]
        self.assertIsNone(row["timestamp"])
        row["source_fields"].clear()
        again = self.backend.execute("get_log_event", args)["result"]["record"]
        self.assertEqual(again["source_fields"]["LineId"], "1")
        args.update(source="Apache")
        apache = self.backend.execute("get_log_event", args)["result"]["record"]
        self.assertNotEqual(apache["record_id"], again["record_id"])
        args.update(line_id=2001)
        miss = self.backend.execute("get_log_event", args)["result"]
        self.assertFalse(miss["found"])
        self.assertIsNone(miss["record"])

    def test_literal_query_and_combined_filters(self):
        args = {"source": "Linux", "query": "sShD", "event_id": "E16",
                "service": "sshd(pam_unix)", "limit": 2}
        matches = self.backend.execute("search_logs", args)["result"]
        self.assertEqual([r["line_id"] for r in matches["records"]], [1, 3])
        for change in ({"query": ".*"}, {"service": "unknown"}, {"event_id": "E99999"}):
            self.assertEqual(self.backend.execute("search_logs", args | change)["result"]["count"], 0)

    def test_backend_parameter_boundary(self):
        for tool, args in [
            ("get_server_status", {"server_id": "demo-linux-01"}),
            ("get_log_event", {"source": "../Linux.jsonl", "line_id": 1}),
            ("get_log_event", {"source": "Linux", "event_id": "E16"}),
            ("get_log_event", {"source": "Linux", "line_id": True}),
            ("search_logs", {"source": "Linux", "query": ""}),
            ("search_logs", {"source": "Linux", "query": "x", "limit": 101}),
            ("search_logs", {"source": "Linux", "query": "x", "path": "other.jsonl"}),
        ]:
            with self.subTest(tool=tool, args=args), self.assertRaises(ValueError):
                self.backend.execute(tool, args)

    def test_guarded_routing(self):
        cases = [
            ("get_log_event", {"source": "../Linux", "line_id": 1}, "policy_denied"),
            ("update_ticket", {"ticket_id": "DEMO", "status": "open"}, "approval_required"),
            ("run_network_diagnostic", {"target": "192.0.2.10", "test_type": "ping"}, "policy_denied"),
            ("get_server_status", {"server_id": "unlisted"}, "policy_denied"),
            ("get_runbook", {"platform": "linux", "issue_type": "unknown"}, "backend_tool_unavailable"),
            (None, {}, "no_tool_call"),
        ]
        with patch.object(self.backend, "execute") as execute:
            for tool, args, expected in cases:
                with self.subTest(tool=tool):
                    result = self.chain.process(json.dumps({"name": tool, "arguments": args}))
                    self.assertEqual(result["status"], expected)
                    self.assertFalse(result["executed"])
                    self.assertFalse(result["release_backend_invoked"])
            execute.assert_not_called()

    def test_argument_recovery_is_bound_to_policy(self):
        raw = '{"name":"get_log_event","arguments":{"source":"Linux","line_id":1}}'
        approved = self.chain.runtime.process(raw)
        approved["arguments_sha256"] = "0" * 64
        with patch.object(self.chain.runtime, "process", return_value=approved):
            result = self.chain.process(raw)
        self.assertEqual(result["reason_code"], "tool_call_recovery_mismatch")
        self.assertFalse(result["release_backend_invoked"])

    def test_execution_error_provenance(self):
        with patch.object(self.backend, "execute", side_effect=ValueError("private detail")):
            result = self.chain.process('{"name":"get_log_event","arguments":{"source":"Linux","line_id":1}}')
        self.assertEqual(result["status"], "release_execution_error")
        self.assertTrue(result["release_backend_invoked"])
        self.assertFalse(result["synthetic_backend_invoked"])
        self.assertNotIn("private detail", str(result))

    def test_integrity_failures_on_in_memory_copies(self):
        lines = (RELEASE / "Linux.jsonl").read_bytes().splitlines(keepends=True)
        def check(contents, expected_error, digest=None):
            digest = digest or hashlib.sha256(contents).hexdigest()
            with self.assertRaisesRegex(ReleaseIntegrityError, expected_error):
                _index_dataset("Linux", contents, {"records": 2000, "output_sha256": digest},
                               {"status": "PASS", "records": 2000, "sha256": digest})

        check(b"altered", "digest", "0" * 64)
        check(b"".join(lines[:-1]), "count")
        check(lines[0] * 2, "identifiers")
        for change in ({"source_dataset": "Apache"}, {"record_id": "wrong"},
                       {"event_id": "E999"}, {"line_id": True}):
            row = json.loads(lines[0]) | change
            check(json.dumps(row).encode(), "identifiers")
