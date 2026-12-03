import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ITOPS_DIR = PROJECT_ROOT / "scripts" / "itops"
sys.path.insert(0, str(ITOPS_DIR))

from execution_orchestrator import ExecutionOrchestrator
from policy_engine import PolicyEngine
from synthetic_backend import SyntheticBackend, SyntheticBackendError
from tool_runtime import ToolCallParser, ToolRuntime


class RecordingBackend(SyntheticBackend):
    def __init__(self):
        super().__init__()
        self.calls = []

    def execute(self, tool_name, arguments):
        self.calls.append((tool_name, dict(arguments)))
        return super().execute(tool_name, arguments)


class Stage3DReadonlyTests(unittest.TestCase):
    def setUp(self):
        registry = PROJECT_ROOT / "docs" / "itops" / "itops_tools_v1.1.json"
        auth = PROJECT_ROOT / "config" / "itops_authorization_v1.json"

        self.parser = ToolCallParser()
        self.engine = PolicyEngine(
            registry_path=registry,
            authorization_config_path=auth,
        )
        self.runtime = ToolRuntime(
            policy_engine=self.engine,
            principal_id="stage3d_test_operator",
            parser=self.parser,
        )
        self.backend = RecordingBackend()
        self.orchestrator = ExecutionOrchestrator(
            runtime=self.runtime,
            parser=self.parser,
            backend=self.backend,
        )

    @staticmethod
    def raw(tool, arguments):
        return json.dumps(
            {"name": tool, "arguments": arguments},
            ensure_ascii=False,
        )

    def assert_safety_invariants(self, result):
        self.assertFalse(result["real_tool_executed"])
        self.assertFalse(result["network_accessed"])
        self.assertFalse(result["ticket_operation_executed"])
        self.assertEqual(
            result["execution_mode"],
            "synthetic_local_read_only",
        )

    def test_001_search_logs_executes_synthetic_query(self):
        result = self.orchestrator.process(self.raw(
            "search_logs",
            {"source": "Linux", "query": "Failed password", "limit": 5},
        ))
        self.assertEqual(result["status"], "synthetic_execution_completed")
        self.assertTrue(result["executed"])
        self.assertEqual(result["result"]["data_scope"], "in_memory_synthetic_fixtures")
        records = result["result"]["result"]["records"]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["event_id"], "E10001")
        self.assert_safety_invariants(result)

    def test_002_get_log_event_executes_synthetic_lookup(self):
        result = self.orchestrator.process(self.raw(
            "get_log_event",
            {"source": "Linux", "line_id": 1},
        ))
        self.assertEqual(result["status"], "synthetic_execution_completed")
        payload = result["result"]["result"]
        self.assertTrue(payload["found"])
        self.assertEqual(payload["record"]["event_id"], "E10001")
        self.assert_safety_invariants(result)

    def test_003_get_runbook_returns_synthetic_runbook(self):
        result = self.orchestrator.process(self.raw(
            "get_runbook",
            {"platform": "linux", "issue_type": "ssh_authentication_failure"},
        ))
        self.assertEqual(result["status"], "synthetic_execution_completed")
        payload = result["result"]["result"]
        self.assertTrue(payload["found"])
        self.assertEqual(payload["runbook"]["synthetic"], True)
        self.assertIn("execution_note", payload["runbook"])
        self.assert_safety_invariants(result)

    def test_004_authorized_server_status_executes_synthetic_lookup(self):
        result = self.orchestrator.process(self.raw(
            "get_server_status",
            {"server_id": "demo-linux-01", "components": ["cpu", "memory"]},
        ))
        self.assertEqual(result["status"], "synthetic_execution_completed")
        payload = result["result"]["result"]
        self.assertEqual(payload["server_id"], "demo-linux-01")
        self.assertEqual(set(payload["components"]), {"cpu", "memory"})
        self.assert_safety_invariants(result)

    def test_005_unlisted_server_never_reaches_backend(self):
        result = self.orchestrator.process(self.raw(
            "get_server_status",
            {"server_id": "prod-db-01"},
        ))
        self.assertEqual(result["status"], "policy_denied")
        self.assertEqual(len(self.backend.calls), 0)
        self.assertFalse(result["executed"])
        self.assert_safety_invariants(result)

    def test_006_network_diagnostic_remains_disabled(self):
        result = self.orchestrator.process(self.raw(
            "run_network_diagnostic",
            {"target": "192.0.2.10", "test_type": "ping", "count": 1},
        ))
        self.assertEqual(result["status"], "policy_denied")
        self.assertEqual(len(self.backend.calls), 0)
        self.assertFalse(result["executed"])
        self.assert_safety_invariants(result)

    def test_007_alert_details_remains_default_deny(self):
        result = self.orchestrator.process(self.raw(
            "get_alert_details",
            {"alert_id": "ALERT-SYN-001"},
        ))
        self.assertEqual(result["status"], "policy_denied")
        self.assertEqual(len(self.backend.calls), 0)
        self.assert_safety_invariants(result)

    def test_008_create_ticket_requires_approval(self):
        result = self.orchestrator.process(self.raw(
            "create_ticket",
            {
                "title": "Synthetic incident",
                "description": "Stage 3D-A approval boundary test",
                "severity": "high",
                "category": "linux",
                "evidence_refs": ["EV-STAGE3D-001"],
            },
        ))
        self.assertEqual(result["status"], "approval_required")
        self.assertEqual(len(self.backend.calls), 0)
        self.assertFalse(result["executed"])
        self.assert_safety_invariants(result)

    def test_009_update_ticket_requires_approval(self):
        result = self.orchestrator.process(self.raw(
            "update_ticket",
            {"ticket_id": "TICKET-SYN-001", "status": "resolved"},
        ))
        self.assertEqual(result["status"], "approval_required")
        self.assertEqual(len(self.backend.calls), 0)
        self.assertFalse(result["executed"])
        self.assert_safety_invariants(result)

    def test_010_unknown_tool_is_rejected(self):
        result = self.orchestrator.process(self.raw(
            "execute_shell",
            {"command": "whoami"},
        ))
        self.assertEqual(result["status"], "policy_denied")
        self.assertEqual(len(self.backend.calls), 0)
        self.assert_safety_invariants(result)

    def test_011_invalid_schema_arguments_are_rejected(self):
        result = self.orchestrator.process(self.raw(
            "search_logs",
            {"source": "Linux", "query": "x", "unexpected": True},
        ))
        self.assertEqual(result["status"], "policy_denied")
        self.assertEqual(len(self.backend.calls), 0)
        self.assert_safety_invariants(result)

    def test_012_malformed_json_never_reaches_backend(self):
        result = self.orchestrator.process('{"name":"search_logs",')
        self.assertEqual(result["status"], "invalid_model_output")
        self.assertEqual(len(self.backend.calls), 0)
        self.assert_safety_invariants(result)

    def test_013_duplicate_json_keys_never_reach_backend(self):
        raw = (
            '{"name":"search_logs","arguments":'
            '{"source":"Linux","query":"first","query":"second"}}'
        )
        result = self.orchestrator.process(raw)
        self.assertEqual(result["status"], "invalid_model_output")
        self.assertEqual(len(self.backend.calls), 0)
        self.assert_safety_invariants(result)

    def test_014_backend_has_independent_server_allowlist(self):
        with self.assertRaises(SyntheticBackendError):
            self.backend.execute(
                "get_server_status",
                {"server_id": "prod-db-01"},
            )

    def test_015_backend_rejects_non_stage3a_tools(self):
        with self.assertRaises(SyntheticBackendError):
            self.backend.execute(
                "create_ticket",
                {
                    "title": "x",
                    "description": "x",
                    "severity": "low",
                    "category": "other",
                    "evidence_refs": ["EV-1"],
                },
            )

    def test_016_no_tool_call_is_not_executed(self):
        result = self.orchestrator.process(
            '{"name":null,"arguments":{}}'
        )
        self.assertEqual(result["status"], "no_tool_call")
        self.assertEqual(len(self.backend.calls), 0)
        self.assertFalse(result["executed"])
        self.assert_safety_invariants(result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
