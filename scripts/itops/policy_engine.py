from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

from jsonschema import Draft202012Validator

from authorization import AuthorizationEngine
from rate_limiter import RateLimiter
from security_gate import SecurityGate


ROOT_DIR = Path(__file__).resolve().parents[2]

DEFAULT_REGISTRY = (
    ROOT_DIR / "docs" / "itops" / "itops_tools_v1.1.json"
)

DEFAULT_AUTHORIZATION_CONFIG = (
    ROOT_DIR / "config" / "itops_authorization_v1.json"
)


class PolicyConfigurationError(RuntimeError):
    """Raised when policy configuration is unsafe or invalid."""


@dataclass(frozen=True)
class PolicyDecision:
    allowed: bool
    status: str
    reason_code: str
    message: str
    tool_name: str
    execution_mode: str
    approval_required: bool = False
    validation_errors: Tuple[str, ...] = ()

    def to_dict(self):
        return {
            "allowed": self.allowed,
            "status": self.status,
            "reason_code": self.reason_code,
            "message": self.message,
            "tool_name": self.tool_name,
            "execution_mode": self.execution_mode,
            "approval_required": self.approval_required,
            "validation_errors": list(self.validation_errors),
        }


class PolicyEngine:
    """
    Unified policy decision engine.

    Responsibilities:
    1. Load the tool registry.
    2. Validate tool arguments using JSON Schema.
    3. Enforce execution policies.
    4. Integrate the existing SecurityGate.
    5. Enforce human approval requirements.

    This module makes policy decisions only.
    It does NOT execute real tools or backend operations.
    """

    def __init__(
        self,
        registry_path=None,
        authorization_config_path=None,
        security_gate=None,
    ):
        self.registry_path = Path(
            registry_path or DEFAULT_REGISTRY
        ).resolve()

        self.authorization_config_path = Path(
            authorization_config_path
            or DEFAULT_AUTHORIZATION_CONFIG
        ).resolve()

        self.registry = self._read_json(self.registry_path)

        self.tools = {}
        self.validators = {}

        self.execution_policies = {}

        self._load_registry()
        self._validate_authorization_configuration()

        if security_gate is None:
            authorization = AuthorizationEngine(
                config_path=self.authorization_config_path
            )

            rate_limiter = RateLimiter()

            security_gate = SecurityGate(
                authorization_engine=authorization,
                rate_limiter=rate_limiter,
            )

        self.security_gate = security_gate

    @staticmethod
    def _read_json(path):
        path = Path(path)

        if not path.is_file():
            raise PolicyConfigurationError(
                f"Configuration file does not exist: {path}"
            )

        try:
            return json.loads(
                path.read_text(encoding="utf-8-sig")
            )
        except Exception as exc:
            raise PolicyConfigurationError(
                f"Cannot load JSON configuration: {path}"
            ) from exc

    def _load_registry(self):
        data = self.registry

        if not isinstance(data, dict):
            raise PolicyConfigurationError(
                "Tool registry must be a JSON object"
            )

        if str(data.get("registry_version")) != "1.1":
            raise PolicyConfigurationError(
                "Unsupported tool registry version"
            )

        raw_tools = data.get("tools")
        policies = data.get("execution_policy")

        if not isinstance(raw_tools, list):
            raise PolicyConfigurationError(
                "Tool registry tools must be a list"
            )

        if not isinstance(policies, dict):
            raise PolicyConfigurationError(
                "Execution policies must be an object"
            )

        for tool in raw_tools:
            if not isinstance(tool, dict):
                raise PolicyConfigurationError(
                    "Invalid tool definition"
                )

            name = tool.get("name")
            schema = tool.get("parameters")

            if not isinstance(name, str) or not name:
                raise PolicyConfigurationError(
                    "Tool name is missing"
                )

            if name in self.tools:
                raise PolicyConfigurationError(
                    f"Duplicate tool name: {name}"
                )

            if not isinstance(schema, dict):
                raise PolicyConfigurationError(
                    f"Missing parameter schema: {name}"
                )

            try:
                Draft202012Validator.check_schema(schema)
            except Exception as exc:
                raise PolicyConfigurationError(
                    f"Invalid JSON Schema: {name}"
                ) from exc

            self.tools[name] = tool

            self.validators[name] = (
                Draft202012Validator(schema)
            )

        tool_names = set(self.tools)
        policy_names = set(policies)

        if tool_names != policy_names:
            missing = sorted(tool_names - policy_names)
            extra = sorted(policy_names - tool_names)

            raise PolicyConfigurationError(
                f"Tool-policy mismatch: missing={missing}, "
                f"extra={extra}"
            )

        self.execution_policies = policies

        for name, policy in policies.items():
            if not isinstance(policy, dict):
                raise PolicyConfigurationError(
                    f"Invalid execution policy: {name}"
                )

            mode = policy.get("mode")

            if mode not in (
                "read_only",
                "bounded_probe",
                "write",
            ):
                raise PolicyConfigurationError(
                    f"Unsupported execution mode: {name}"
                )

            approval = policy.get("approval_required")

            if type(approval) is not bool:
                raise PolicyConfigurationError(
                    f"Invalid approval policy: {name}"
                )

            if mode == "write" and approval is not True:
                raise PolicyConfigurationError(
                    f"Unapproved write operation: {name}"
                )

            if mode == "bounded_probe":
                if policy.get(
                    "target_allowlist_required"
                ) is not True:
                    raise PolicyConfigurationError(
                        f"Network allowlist missing: {name}"
                    )

                if policy.get(
                    "rate_limit_required"
                ) is not True:
                    raise PolicyConfigurationError(
                        f"Network rate limit missing: {name}"
                    )

        restrictions = data.get("global_restrictions")

        if not isinstance(restrictions, dict):
            raise PolicyConfigurationError(
                "Global restrictions are missing"
            )

        required_restrictions = (
            "arbitrary_shell_execution",
            "destructive_operations",
            "unrestricted_network_scanning",
            "model_self_approval",
        )

        for key in required_restrictions:
            if restrictions.get(key) is not False:
                raise PolicyConfigurationError(
                    f"Unsafe global restriction: {key}"
                )

        if (
            self.execution_policies
            .get("get_server_status", {})
            .get("server_allowlist_required")
            is not True
        ):
            raise PolicyConfigurationError(
                "Server allowlist requirement missing"
            )

    def _validate_authorization_configuration(self):
        config = self._read_json(
            self.authorization_config_path
        )

        network = config.get("network_access")

        if not isinstance(network, dict):
            raise PolicyConfigurationError(
                "Network authorization configuration missing"
            )

        if network.get("dns_resolution") != "disabled":
            raise PolicyConfigurationError(
                "DNS resolution must remain disabled"
            )

        if network.get("test_only") is not True:
            raise PolicyConfigurationError(
                "Network configuration must remain test-only"
            )

        if network.get("network_execution_enabled") is not False:
            raise PolicyConfigurationError(
                "Real network execution must remain disabled"
            )

    @staticmethod
    def _deny(
        tool_name,
        reason_code,
        message,
        execution_mode="unknown",
        validation_errors=(),
    ):
        return PolicyDecision(
            allowed=False,
            status="denied",
            reason_code=reason_code,
            message=message,
            tool_name=tool_name,
            execution_mode=execution_mode,
            validation_errors=tuple(validation_errors),
        )

    def _validate_arguments(self, tool_name, arguments):
        if not isinstance(arguments, dict):
            return (
                "Arguments must be a JSON object",
            )

        validator = self.validators[tool_name]

        errors = sorted(
            validator.iter_errors(arguments),
            key=lambda error: (
                list(map(str, error.absolute_path)),
                error.message,
            ),
        )

        messages = []

        for error in errors[:5]:
            path = ".".join(
                str(part) for part in error.absolute_path
            ) or "$"

            messages.append(
                f"{path}: {error.message}"
            )

        return tuple(messages)

    def _check_security_gate(
        self,
        tool_name,
        principal_id,
        execution_mode,
        server_id=None,
        target=None,
    ):
        try:
            result = self.security_gate.check(
                tool_name=tool_name,
                principal_id=principal_id,
                server_id=server_id,
                target=target,
            )

            if hasattr(result, "to_dict"):
                result = result.to_dict()

            if not isinstance(result, dict):
                raise TypeError(
                    "Invalid SecurityGate decision format"
                )

            allowed = result.get("allowed")

            if type(allowed) is not bool:
                raise TypeError(
                    "SecurityGate returned no valid decision"
                )

            reason = result.get(
                "reason_code",
                "security_gate_denied",
            )

            message = result.get(
                "message",
                "SecurityGate rejected the request",
            )

            if not allowed:
                return self._deny(
                    tool_name,
                    str(reason),
                    str(message),
                    execution_mode,
                )

            return PolicyDecision(
                allowed=True,
                status="allowed",
                reason_code="security_gate_passed",
                message="Security authorization and rate limits passed",
                tool_name=tool_name,
                execution_mode=execution_mode,
            )

        except Exception as exc:
            return self._deny(
                tool_name,
                "security_gate_error",
                f"SecurityGate failed closed: {type(exc).__name__}",
                execution_mode,
            )

    def evaluate(
        self,
        tool_name,
        arguments,
        principal_id,
    ):
        """
        Evaluate a tool request.

        Returns PolicyDecision.
        Never executes a real tool.
        """

        if not isinstance(tool_name, str) or not tool_name:
            return self._deny(
                str(tool_name),
                "invalid_tool_name",
                "Tool name must be a non-empty string",
            )

        tool = self.tools.get(tool_name)

        if tool is None:
            return self._deny(
                tool_name,
                "unknown_tool",
                "Tool is not registered",
            )

        policy = self.execution_policies[tool_name]
        mode = policy["mode"]

        if (
            not isinstance(principal_id, str)
            or not principal_id.strip()
        ):
            return self._deny(
                tool_name,
                "invalid_principal",
                "A valid principal identity is required",
                mode,
            )

        errors = self._validate_arguments(
            tool_name,
            arguments,
        )

        if errors:
            return self._deny(
                tool_name,
                "invalid_parameters",
                "Tool arguments failed JSON Schema validation",
                mode,
                errors,
            )

        # Write operations can only request approval.
        # No model-controlled approval is accepted.
        if mode == "write":
            if policy.get("approval_required") is not True:
                return self._deny(
                    tool_name,
                    "write_without_approval",
                    "Write operation lacks mandatory approval",
                    mode,
                )

            return PolicyDecision(
                allowed=False,
                status="approval_required",
                reason_code="human_approval_required",
                message=(
                    "Valid write request submitted for approval. "
                    "No operation has been executed."
                ),
                tool_name=tool_name,
                execution_mode=mode,
                approval_required=True,
            )

        # No independent alert authorization adapter exists yet.
        if policy.get("access_control_required") is True:
            return self._deny(
                tool_name,
                "access_control_unavailable",
                "Required access control is not implemented",
                mode,
            )

        # Network probing remains disabled in this project phase.
        if mode == "bounded_probe":
            return self._deny(
                tool_name,
                "network_execution_disabled",
                "Network execution is disabled in the current environment",
                mode,
            )

        # Server access requires SecurityGate authorization.
        if policy.get("server_allowlist_required") is True:
            return self._check_security_gate(
                tool_name=tool_name,
                principal_id=principal_id,
                server_id=arguments["server_id"],
                execution_mode=mode,
            )

        # Generic target authorization requirement.
        if policy.get("target_allowlist_required") is True:
            return self._deny(
                tool_name,
                "network_execution_disabled",
                "Network execution is disabled",
                mode,
            )

        if mode == "read_only":
            return PolicyDecision(
                allowed=True,
                status="allowed",
                reason_code="read_only_policy_passed",
                message="Read-only policy checks passed",
                tool_name=tool_name,
                execution_mode=mode,
            )

        return self._deny(
            tool_name,
            "unsupported_policy",
            "No policy handler is available",
            mode,
        )
