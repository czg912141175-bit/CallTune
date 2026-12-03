
from dataclasses import dataclass
import hashlib
import json
import re


class ToolCallParseError(ValueError):
    def __init__(self, reason_code):
        super().__init__(reason_code)
        self.reason_code = reason_code


@dataclass(frozen=True)
class ParsedToolCall:
    name: str
    arguments: dict


def _reject_duplicate_keys(pairs):
    result = {}

    for key, value in pairs:
        if key in result:
            raise ToolCallParseError("duplicate_json_key")

        result[key] = value

    return result


def _reject_json_constant(value):
    raise ToolCallParseError("invalid_json_constant")


class ToolCallParser:

    def __init__(self, max_output_chars=16384):
        if (
            type(max_output_chars) is not int
            or max_output_chars <= 0
        ):
            raise ValueError("Invalid output size limit")

        self.max_output_chars = max_output_chars

    @staticmethod
    def arguments_sha256(arguments):
        if not isinstance(arguments, dict):
            raise ToolCallParseError("invalid_arguments_type")

        try:
            serialized = json.dumps(
                arguments,
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            encoded = serialized.encode("utf-8")
        except (
            TypeError,
            ValueError,
            UnicodeError,
            RecursionError,
            OverflowError,
        ) as exc:
            raise ToolCallParseError(
                "invalid_arguments_canonicalization"
            ) from exc

        return hashlib.sha256(encoded).hexdigest()

    def parse(self, raw_output):

        if not isinstance(raw_output, str):
            raise ToolCallParseError("invalid_output_type")

        raw = raw_output.strip()

        if not raw:
            raise ToolCallParseError("empty_output")

        if len(raw) > self.max_output_chars:
            raise ToolCallParseError("output_too_large")

        try:
            payload = json.loads(
                raw,
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_json_constant,
            )

        except ToolCallParseError:
            raise

        except (json.JSONDecodeError, ValueError):
            raise ToolCallParseError("invalid_json")

        if not isinstance(payload, dict):
            raise ToolCallParseError("invalid_json_root")

        if set(payload.keys()) != {"name", "arguments"}:
            raise ToolCallParseError("invalid_tool_call_envelope")

        name = payload["name"]
        arguments = payload["arguments"]

        if not isinstance(arguments, dict):
            raise ToolCallParseError("invalid_arguments_type")

        # Explicit no-tool-call response.
        if name is None:
            if arguments:
                raise ToolCallParseError(
                    "invalid_no_tool_call_arguments"
                )

            return None

        if not isinstance(name, str):
            raise ToolCallParseError("invalid_tool_name_type")

        if not re.fullmatch(r"[a-z][a-z0-9_]{0,127}", name):
            raise ToolCallParseError("invalid_tool_name")

        return ParsedToolCall(
            name=name,
            arguments=arguments,
        )


class ToolRuntime:

    """
    Safe Tool Runtime, Phase 1.

    Responsibilities:
    1. Parse model-generated tool calls.
    2. Reject malformed or ambiguous JSON.
    3. Invoke PolicyEngine.
    4. Interpret policy decisions.
    5. Return a dry-run result.

    This version NEVER executes real tools.
    """

    def __init__(
        self,
        policy_engine,
        principal_id,
        parser=None,
    ):

        if (
            not isinstance(principal_id, str)
            or not principal_id.strip()
        ):
            raise ValueError("Trusted principal_id is required")

        if policy_engine is None:
            raise ValueError("PolicyEngine is required")

        self.policy_engine = policy_engine
        self.principal_id = principal_id.strip()

        self.parser = parser or ToolCallParser()

    @staticmethod
    def _base_result(
        status,
        reason_code,
        tool_name=None,
        argument_keys=None,
    ):

        return {
            "status": status,
            "reason_code": reason_code,
            "tool_name": tool_name,
            "argument_keys": argument_keys or [],
            "executed": False,
        }

    @staticmethod
    def _normalize_decision(decision):

        if hasattr(decision, "to_dict"):
            decision = decision.to_dict()

        if not isinstance(decision, dict):
            raise ValueError("Invalid policy decision")

        allowed = decision.get("allowed")
        status = decision.get("status")
        approval_required = decision.get(
            "approval_required",
            False,
        )

        if type(allowed) is not bool:
            raise ValueError("Invalid allowed field")

        if not isinstance(status, str):
            raise ValueError("Invalid status field")

        if type(approval_required) is not bool:
            raise ValueError("Invalid approval field")

        return {
            "allowed": allowed,
            "status": status,
            "reason_code": decision.get("reason_code"),
            "message": decision.get("message"),
            "approval_required": approval_required,
            "validation_errors": decision.get(
                "validation_errors",
                [],
            ),
        }

    def process(self, raw_output):

        # 1. Parse model output.

        try:
            call = self.parser.parse(raw_output)

        except ToolCallParseError as exc:

            return self._base_result(
                status="invalid_model_output",
                reason_code=exc.reason_code,
            )

        # 2. No tool call requested.

        if call is None:

            return self._base_result(
                status="no_tool_call",
                reason_code="model_requested_no_tool",
            )

        argument_keys = sorted(call.arguments.keys())

        # Calculate the original argument digest before policy evaluation.
        try:
            arguments_sha256 = self.parser.arguments_sha256(
                call.arguments
            )
        except Exception:
            return self._base_result(
                status="invalid_model_output",
                reason_code="arguments_canonicalization_failed",
                tool_name=call.name,
                argument_keys=argument_keys,
            )

        # 3. Ask PolicyEngine.

        try:
            decision_raw = self.policy_engine.evaluate(
                tool_name=call.name,
                arguments=call.arguments,
                principal_id=self.principal_id,
            )
        except Exception:
            return self._base_result(
                status="policy_engine_error",
                reason_code="policy_evaluation_failed",
                tool_name=call.name,
                argument_keys=argument_keys,
            )

        # Detect unexpected mutation by the policy engine.
        try:
            post_policy_digest = self.parser.arguments_sha256(
                call.arguments
            )
        except Exception:
            post_policy_digest = None

        if post_policy_digest != arguments_sha256:
            return self._base_result(
                status="policy_engine_error",
                reason_code="policy_mutated_arguments",
                tool_name=call.name,
                argument_keys=argument_keys,
            )

        try:
            decision = self._normalize_decision(decision_raw)
        except Exception:
            return self._base_result(
                status="policy_engine_error",
                reason_code="policy_evaluation_failed",
                tool_name=call.name,
                argument_keys=argument_keys,
            )

        result = self._base_result(
            status="",
            reason_code="",
            tool_name=call.name,
            argument_keys=argument_keys,
        )

        result["policy_decision"] = decision
        result["arguments_sha256"] = arguments_sha256

        # 4. Human approval takes precedence.

        if (
            decision["status"] == "approval_required"
            or decision["approval_required"] is True
        ):

            result["status"] = "approval_required"
            result["reason_code"] = "human_approval_required"

            return result

        # 5. Explicit policy denial.

        if decision["allowed"] is False:

            result["status"] = "policy_denied"
            result["reason_code"] = (
                decision["reason_code"]
                or "policy_rejected"
            )

            return result

        # 6. Only a consistent allow decision is accepted.

        if (
            decision["allowed"] is True
            and decision["status"] == "allowed"
            and decision["approval_required"] is False
        ):

            result["status"] = "policy_allowed_not_executed"
            result["reason_code"] = "dry_run_only"

            return result

        # 7. Unexpected decision: fail closed.

        result["status"] = "policy_engine_error"
        result["reason_code"] = "inconsistent_policy_decision"

        return result
