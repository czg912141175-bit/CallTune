"""
Dispatch policy-approved calls to a host-selected local read-only backend.
"""


class ExecutionOrchestrator:
    def __init__(self, runtime, parser, backend):
        self.runtime = runtime
        self.parser = parser
        self.backend = backend
        self._release = getattr(backend, "execution_mode", None) == "release_loghub_local_read_only"

    def _safety_fields(self):
        fields = {
            "execution_mode": self.backend.execution_mode if self._release else "synthetic_local_read_only",
            "real_tool_executed": False,
            "network_accessed": False,
            "ticket_operation_executed": False,
            "synthetic_backend_invoked": False,
        }
        if self._release:
            fields["release_backend_invoked"] = False
        return fields

    def process(self, raw_output):
        # ToolRuntime performs the authoritative parse and policy evaluation.
        runtime_result = self.runtime.process(raw_output)

        if not isinstance(runtime_result, dict):
            result = {
                "status": "runtime_error",
                "reason_code": "invalid_runtime_result",
                "tool_name": None,
                "argument_keys": [],
                "executed": False,
            }
            result.update(self._safety_fields())
            return result

        result = dict(runtime_result)
        result.update(self._safety_fields())

        # Denials, approval requests, malformed outputs and no-tool responses
        # are terminal. They must never reach the backend.
        if result.get("status") != "policy_allowed_not_executed":
            return result

        decision = result.get("policy_decision")
        if not isinstance(decision, dict):
            result.update({
                "status": "policy_engine_error",
                "reason_code": "missing_policy_decision",
                "executed": False,
            })
            return result

        if (
            decision.get("allowed") is not True
            or decision.get("status") != "allowed"
            or decision.get("approval_required") is not False
        ):
            result.update({
                "status": "policy_engine_error",
                "reason_code": "inconsistent_policy_decision",
                "executed": False,
            })
            return result

        # ToolRuntime intentionally does not expose raw arguments in its result.
        # Re-parse the same immutable JSON string; this does not re-run policy.
        try:
            call = self.parser.parse(raw_output)
            digest = self.parser.arguments_sha256(call.arguments) if call else None
        except Exception:
            result.update({
                "status": "invalid_model_output",
                "reason_code": "argument_recovery_failed",
                "executed": False,
            })
            return result

        if (call is None or call.name != result.get("tool_name") or
                digest != result.get("arguments_sha256")):
            result.update({
                "status": "policy_engine_error",
                "reason_code": "tool_call_recovery_mismatch",
                "executed": False,
            })
            return result

        if self._release and call.name not in self.backend.SAFE_TOOLS:
            result.update(status="backend_tool_unavailable", reason_code="outside_release_allowlist")
            return result

        prefix = "release" if self._release else "synthetic"
        invoked = f"{prefix}_backend_invoked"
        try:
            payload = self.backend.execute(call.name, call.arguments)
        except Exception as exc:
            result.update({
                "status": f"{prefix}_execution_error",
                "reason_code": f"{prefix}_backend_error",
                "executed": False,
                invoked: True,
                "backend_error_type": type(exc).__name__,
            })
            return result

        result.update({
            "status": f"{prefix}_execution_completed",
            "reason_code": f"{prefix}_backend_success",
            "executed": True,
            invoked: True,
            "real_tool_executed": self._release,
            "result": payload,
        })
        return result
