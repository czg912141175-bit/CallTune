import hmac

from tool_runtime import ToolCallParser


class ApprovalRuntimeAdapter:
    """
    Connect ToolRuntime to ApprovalLedger.

    Security properties:
    - Host-controlled requester identity.
    - Host-controlled idempotency key.
    - Only policy-approved write requests enter the ledger.
    - Approval never executes a real tool.
    """

    def __init__(
        self,
        tool_runtime,
        approval_ledger,
        requester_id,
        parser=None,
        expires_in_seconds=900,
    ):
        if not callable(getattr(tool_runtime, "process", None)):
            raise TypeError("tool_runtime.process is required")

        if not callable(
            getattr(approval_ledger, "create_request", None)
        ):
            raise TypeError("approval_ledger.create_request is required")

        if (
            not isinstance(requester_id, str)
            or not requester_id.strip()
        ):
            raise ValueError("Invalid requester identity")

        if type(expires_in_seconds) is not int or expires_in_seconds <= 0:
            raise ValueError("Invalid approval TTL")

        runtime_principal = getattr(
            tool_runtime, "principal_id", None
        )

        if runtime_principal is not None:
            if (
                not isinstance(runtime_principal, str)
                or runtime_principal.strip() != requester_id.strip()
            ):
                raise ValueError(
                    "Requester identity does not match ToolRuntime"
                )

        self.tool_runtime = tool_runtime
        self.approval_ledger = approval_ledger
        self.requester_id = requester_id.strip()
        self.expires_in_seconds = expires_in_seconds

        runtime_parser = getattr(tool_runtime, "parser", None)

        if runtime_parser is not None:
            if parser is not None and parser is not runtime_parser:
                raise ValueError(
                    "ApprovalRuntimeAdapter must reuse ToolRuntime parser"
                )
            self.parser = runtime_parser
        else:
            self.parser = parser if parser is not None else ToolCallParser()


    @staticmethod
    def _not_persisted(runtime_result, reason_code, error_type=None):
        result = dict(runtime_result)

        result.update({
            "status": "approval_request_not_persisted",
            "reason_code": reason_code,
            "approval_recorded": False,
            "executed": False,
        })

        if error_type:
            result["error_type"] = error_type

        return result

    @staticmethod
    def _safe_metadata(record):
        allowed_fields = (
            "request_id",
            "status",
            "created",
            "requested_by",
            "arguments_sha256",
            "created_at_ms",
            "expires_at_ms",
        )

        return {
            key: record[key]
            for key in allowed_fields
            if key in record
        }

    def process(self, raw_output, *, idempotency_key=None):
        # 1. Run the original security runtime first.
        runtime_result = self.tool_runtime.process(raw_output)

        if not isinstance(runtime_result, dict):
            return {
                "status": "approval_adapter_error",
                "reason_code": "invalid_runtime_result",
                "approval_recorded": False,
                "executed": False,
            }

        # 2. Non-approval requests retain their original behavior.
        if runtime_result.get("status") != "approval_required":
            return runtime_result

        # 3. Verify that the policy explicitly requires approval.
        decision = runtime_result.get("policy_decision")

        if (
            not isinstance(decision, dict)
            or decision.get("status") != "approval_required"
            or decision.get("approval_required") is not True
        ):
            return self._not_persisted(
                runtime_result,
                "inconsistent_approval_decision",
            )

        # 4. Idempotency key must come from the host.
        if (
            not isinstance(idempotency_key, str)
            or not idempotency_key.strip()
        ):
            return self._not_persisted(
                runtime_result,
                "host_idempotency_key_required",
            )

        # 5. Parse the original output to recover full arguments.
        try:
            call = self.parser.parse(raw_output)

        except Exception as exc:
            return self._not_persisted(
                runtime_result,
                "approval_call_parse_failed",
                type(exc).__name__,
            )

        if call is None or not isinstance(call.arguments, dict):
            return self._not_persisted(
                runtime_result,
                "invalid_approval_tool_call",
            )

        # 6. Cross-check the parsed request against ToolRuntime.
        if call.name != runtime_result.get("tool_name"):
            return self._not_persisted(
                runtime_result,
                "tool_name_mismatch",
            )

        argument_keys = sorted(call.arguments.keys())

        if argument_keys != runtime_result.get("argument_keys"):
            return self._not_persisted(
                runtime_result,
                "argument_keys_mismatch",
            )

        # 7. Verify the complete canonical argument digest.
        runtime_digest = runtime_result.get("arguments_sha256")

        try:
            parsed_digest = self.parser.arguments_sha256(
                call.arguments
            )
        except Exception as exc:
            return self._not_persisted(
                runtime_result,
                "approval_argument_digest_failed",
                type(exc).__name__,
            )

        if (
            not isinstance(runtime_digest, str)
            or len(runtime_digest) != 64
            or not hmac.compare_digest(
                runtime_digest,
                parsed_digest,
            )
        ):
            return self._not_persisted(
                runtime_result,
                "arguments_digest_mismatch",
            )

        # 8. Persist the request. Never execute it.
        try:
            record = self.approval_ledger.create_request(
                tool_name=call.name,
                arguments=call.arguments,
                requested_by=self.requester_id,
                expires_in_seconds=self.expires_in_seconds,
                idempotency_key=idempotency_key.strip(),
            )

        except Exception as exc:
            return self._not_persisted(
                runtime_result,
                "approval_ledger_write_failed",
                type(exc).__name__,
            )

        if not isinstance(record, dict):
            return self._not_persisted(
                runtime_result,
                "invalid_ledger_record",
            )

        record_status = record.get("status")

        status_mapping = {
            "pending": (
                "approval_pending",
                "approval_request_recorded",
            ),
            "approved": (
                "approval_approved_not_executed",
                "approval_recorded_no_execution",
            ),
            "rejected": (
                "approval_rejected",
                "approval_request_rejected",
            ),
            "expired": (
                "approval_expired",
                "approval_request_expired",
            ),
        }

        mapped = status_mapping.get(record_status)

        if mapped is None:
            result = dict(runtime_result)
            result.update({
                "status": "approval_recorded_unknown_state",
                "reason_code": "unknown_ledger_status",
                "approval_recorded": True,
                "executed": False,
                "approval_request": self._safe_metadata(record),
            })
            return result

        # 9. Return only safe approval metadata.
        result = dict(runtime_result)

        result.update({
            "status": mapped[0],
            "reason_code": mapped[1],
            "approval_recorded": True,
            "executed": False,
            "approval_request": self._safe_metadata(record),
        })

        return result
