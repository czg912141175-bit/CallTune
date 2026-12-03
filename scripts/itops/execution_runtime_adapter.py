# -*- coding: utf-8 -*-
"""Approved-request execution adapter for CallTune.

This adapter accepts an approval request ID, never raw model output.
All executor callbacks are host-provided trusted functions. The adapter
does not implement shell, network, ticketing, or other external operations.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
from typing import Callable, Mapping

from approval_ledger import _canonical_arguments


WRITE_TOOLS = frozenset({"create_ticket", "update_ticket"})


class ExecutionRuntimeAdapter:
    """Claim and dispatch an already-approved write request through a
    host-provided executor registry.

    The execution ledger provides exclusive claim semantics. This class does
    not claim exactly-once external side effects: a process crash after an
    external side effect but before recording completion still requires
    reconciliation by the host application.
    """

    def __init__(
        self,
        approval_ledger,
        execution_ledger,
        worker_id: str,
        executors: Mapping[str, Callable[[dict], object]],
        max_result_bytes: int = 65536,
    ):
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id must be a non-empty host identity")
        if not isinstance(executors, Mapping):
            raise TypeError("executors must be a host-provided mapping")
        if isinstance(max_result_bytes, bool) or not isinstance(max_result_bytes, int):
            raise TypeError("max_result_bytes must be an integer")
        if max_result_bytes < 1:
            raise ValueError("max_result_bytes must be positive")

        normalized = {}
        for tool_name, handler in executors.items():
            if tool_name not in WRITE_TOOLS:
                raise ValueError("executor registered for a non-write or unknown tool")
            if not callable(handler):
                raise TypeError("every executor must be callable")
            normalized[tool_name] = handler

        for name in ("get_request",):
            if not callable(getattr(approval_ledger, name, None)):
                raise TypeError(f"approval_ledger.{name} is required")
        for name in ("claim", "mark_succeeded", "mark_failed", "get_execution"):
            if not callable(getattr(execution_ledger, name, None)):
                raise TypeError(f"execution_ledger.{name} is required")

        self.approval_ledger = approval_ledger
        self.execution_ledger = execution_ledger
        self.worker_id = worker_id.strip()
        self.executors = dict(normalized)
        self.max_result_bytes = max_result_bytes

    @staticmethod
    def _result(status, reason_code, executed=False, **extra):
        result = {
            "status": status,
            "reason_code": reason_code,
            "executed": bool(executed),
        }
        result.update(extra)
        return result

    @staticmethod
    def _extract_arguments(record):
        """Accept the ledger's object form or its canonical JSON form."""
        value = record.get("arguments")
        if isinstance(value, dict):
            return value
        if isinstance(value, str):
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return parsed

        value = record.get("arguments_json")
        if isinstance(value, str):
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return parsed
        raise ValueError("approved request does not expose an argument object")

    @staticmethod
    def _digest_result(value, max_bytes):
        serialized = json.dumps(
            value,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        encoded = serialized.encode("utf-8")
        if len(encoded) > max_bytes:
            raise ValueError("executor result exceeds configured size limit")
        return hashlib.sha256(encoded).hexdigest()

    def _mark_failed(self, request_id, error_code, executed=True):
        try:
            self.execution_ledger.mark_failed(
                request_id,
                self.worker_id,
                error_code=error_code,
            )
            record = self.execution_ledger.get_execution(request_id)
            return self._result(
                "execution_failed",
                error_code,
                executed=executed,
                execution=record if isinstance(record, dict) else None,
            )
        except Exception as exc:
            return self._result(
                "execution_state_update_failed",
                "execution_failure_persistence_failed",
                executed=executed,
                error_type=type(exc).__name__,
            )

    def execute_approved(self, request_id):
        """Execute one approved request using a host-provided callback.

        The callback receives a defensive copy of the approved arguments and
        must return a JSON-serializable result. Only its SHA256 is persisted.
        """
        if not isinstance(request_id, str) or not request_id.strip():
            return self._result("invalid_request", "request_id_required")
        request_id = request_id.strip()

        # 1. Load and validate the authoritative approval record.
        try:
            approval = self.approval_ledger.get_request(request_id)
        except Exception as exc:
            return self._result(
                "approval_request_unavailable",
                "approval_request_lookup_failed",
                error_type=type(exc).__name__,
            )

        if not isinstance(approval, dict):
            return self._result(
                "approval_request_unavailable",
                "invalid_approval_record",
            )

        if approval.get("status") != "approved":
            return self._result(
                "not_executable",
                "approval_not_approved",
                approval_status=approval.get("status"),
            )

        tool_name = approval.get("tool_name")
        if tool_name not in WRITE_TOOLS:
            return self._result(
                "not_executable",
                "tool_not_permitted_for_approved_execution",
            )

        handler = self.executors.get(tool_name)
        if handler is None:
            return self._result(
                "executor_unavailable",
                "host_executor_not_registered",
                tool_name=tool_name,
            )

        # 2. Verify the approved argument object against its immutable digest.
        try:
            arguments = self._extract_arguments(approval)
            _serialized, actual_digest = _canonical_arguments(arguments)
        except Exception as exc:
            return self._result(
                "approval_integrity_error",
                "approved_arguments_invalid",
                error_type=type(exc).__name__,
            )

        expected_digest = approval.get("arguments_sha256")
        if (
            not isinstance(expected_digest, str)
            or len(expected_digest) != 64
            or not hmac.compare_digest(expected_digest, actual_digest)
        ):
            return self._result(
                "approval_integrity_error",
                "approved_arguments_digest_mismatch",
            )

        # 3. Atomically claim the approved request. No callback runs before
        #    the claim has been recorded and independently verified.
        try:
            self.execution_ledger.claim(request_id, self.worker_id)
            claim_record = self.execution_ledger.get_execution(request_id)
        except Exception as exc:
            return self._result(
                "execution_claim_rejected",
                "execution_claim_failed",
                error_type=type(exc).__name__,
            )

        if not isinstance(claim_record, dict):
            return self._mark_failed(
                request_id,
                "execution_claim_record_invalid",
                executed=False,
            )

        claim_valid = (
            claim_record.get("status") == "claimed"
            and claim_record.get("worker_id") == self.worker_id
            and claim_record.get("tool_name") == tool_name
            and claim_record.get("arguments_sha256") == actual_digest
        )
        if not claim_valid:
            return self._mark_failed(
                request_id,
                "execution_claim_integrity_error",
                executed=False,
            )

        # 4. Invoke only the host-provided callback selected by the approved
        #    tool name. Model output cannot choose or replace this callback.
        try:
            handler_result = handler(copy.deepcopy(arguments))
        except Exception as exc:
            failure = self._mark_failed(request_id, "host_executor_failed")
            failure["error_type"] = type(exc).__name__
            return failure

        # 5. Persist only a bounded result digest, never arbitrary result data.
        try:
            result_digest = self._digest_result(
                handler_result,
                self.max_result_bytes,
            )
        except Exception as exc:
            failure = self._mark_failed(
                request_id,
                "host_executor_returned_invalid_result",
            )
            failure["error_type"] = type(exc).__name__
            return failure

        try:
            self.execution_ledger.mark_succeeded(
                request_id,
                self.worker_id,
                result_sha256=result_digest,
            )
            final_record = self.execution_ledger.get_execution(request_id)
        except Exception as exc:
            # Do not retry the callback here. The external side effect may
            # already have occurred; the host must reconcile this condition.
            return self._result(
                "execution_state_update_failed",
                "execution_success_persistence_failed",
                executed=True,
                result_sha256=result_digest,
                error_type=type(exc).__name__,
            )

        if not isinstance(final_record, dict) or final_record.get("status") != "succeeded":
            return self._result(
                "execution_state_update_failed",
                "execution_success_state_unverified",
                executed=True,
                result_sha256=result_digest,
            )

        return self._result(
            "execution_succeeded",
            "approved_request_executed",
            executed=True,
            tool_name=tool_name,
            result_sha256=result_digest,
            execution=final_record,
        )
