import ipaddress
import json
import math
import re
import threading
import time

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[2]
    / "config"
    / "itops_rate_limits_v1.json"
)

PRINCIPAL_PATTERN = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,63}$"
)

LABEL_PATTERN = re.compile(
    r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$"
)

LIMIT_NAMES = {
    "per_principal_tool",
    "network_per_principal",
    "network_per_target",
    "network_global",
}


class RateLimitConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class RateLimitDecision:

    allowed: bool

    reason_code: str

    message: str

    retry_after_seconds: int = 0

    remaining: Optional[int] = None

    limited_scope: Optional[str] = None

    def to_dict(self):

        return {
            "allowed": self.allowed,
            "reason_code": self.reason_code,
            "message": self.message,
            "retry_after_seconds": self.retry_after_seconds,
            "remaining": self.remaining,
            "limited_scope": self.limited_scope,
        }


class RateLimiter:

    def __init__(
        self,
        config_path=None,
        clock=None
    ):

        self.config_path = (
            Path(config_path)
            if config_path is not None
            else DEFAULT_CONFIG_PATH
        )

        self.clock = clock or time.monotonic

        self._lock = threading.Lock()

        self._events = {}

        if not self.config_path.is_file():

            raise RateLimitConfigError(
                "Rate limit configuration not found"
            )

        try:

            self.config = json.loads(
                self.config_path.read_text(
                    encoding="utf-8-sig"
                )
            )

        except Exception as exc:

            raise RateLimitConfigError(
                "Unable to load rate limit configuration"
            ) from exc

        self._validate_config()

        self.known_tools = frozenset(
            self.config["known_tools"]
        )

        self.limits = self.config["limits"]

    # --------------------------------------------------------
    # Configuration validation
    # --------------------------------------------------------

    def _validate_config(self):

        config = self.config

        if not isinstance(config, dict):

            raise RateLimitConfigError(
                "Configuration root must be an object"
            )

        if config.get("config_version") != "1.0":

            raise RateLimitConfigError(
                "Unsupported configuration version"
            )

        if config.get("environment") != "local_test":

            raise RateLimitConfigError(
                "Only local_test environment is supported"
            )

        if config.get("storage") != "in_memory":

            raise RateLimitConfigError(
                "Only in-memory storage is supported"
            )

        tools = config.get("known_tools")

        if not isinstance(tools, list):

            raise RateLimitConfigError(
                "known_tools must be a list"
            )

        if not tools or any(
            not isinstance(item, str) or not item
            for item in tools
        ):

            raise RateLimitConfigError(
                "Invalid tool names"
            )

        if len(tools) != len(set(tools)):

            raise RateLimitConfigError(
                "Duplicate tool names"
            )

        if "run_network_diagnostic" not in tools:

            raise RateLimitConfigError(
                "Network diagnostic tool must be registered"
            )

        limits = config.get("limits")

        if not isinstance(limits, dict):

            raise RateLimitConfigError(
                "Invalid limits configuration"
            )

        if set(limits.keys()) != LIMIT_NAMES:

            raise RateLimitConfigError(
                "Missing or unexpected rate limit rules"
            )

        for name, rule in limits.items():

            if not isinstance(rule, dict):

                raise RateLimitConfigError(
                    f"Invalid rate rule: {name}"
                )

            maximum = rule.get("max_calls")
            window = rule.get("window_seconds")

            if type(maximum) is not int or maximum < 1:

                raise RateLimitConfigError(
                    f"Invalid max_calls: {name}"
                )

            if type(window) is not int or window < 1:

                raise RateLimitConfigError(
                    f"Invalid window_seconds: {name}"
                )

    # --------------------------------------------------------
    # Target normalization
    # No DNS resolution.
    # --------------------------------------------------------

    @staticmethod
    def _normalize_target(target):

        if not isinstance(target, str):
            return None

        if not target or len(target) > 253:
            return None

        if target != target.strip():
            return None

        if not target.isascii():
            return None

        if any(
            char.isspace() for char in target
        ):
            return None

        if any(
            char in target
            for char in ("*", "/", "\\", "?", "#", "@", ":")
        ):
            return None

        try:

            address = ipaddress.ip_address(target)

            if address.version != 4:
                return None

            return str(address)

        except ValueError:
            pass

        if re.fullmatch(r"[0-9.]+", target):
            return None

        candidate = target.lower()

        if candidate.endswith("."):
            return None

        labels = candidate.split(".")

        if len(labels) < 2:
            return None

        for label in labels:

            if not LABEL_PATTERN.fullmatch(label):
                return None

        if not re.fullmatch(r"[a-z]{2,63}", labels[-1]):
            return None

        return candidate

    # --------------------------------------------------------
    # Build rate limit scopes
    # --------------------------------------------------------

    def _build_scopes(
        self,
        tool_name,
        principal_id,
        target
    ):

        scopes = []

        scopes.append((
            "per_principal_tool",
            (
                "principal_tool",
                principal_id,
                tool_name
            )
        ))

        if tool_name == "run_network_diagnostic":

            normalized_target = self._normalize_target(
                target
            )

            if normalized_target is None:

                return None

            scopes.extend([

                (
                    "network_per_principal",
                    (
                        "network_principal",
                        principal_id
                    )
                ),

                (
                    "network_per_target",
                    (
                        "network_target",
                        normalized_target
                    )
                ),

                (
                    "network_global",
                    (
                        "network_global",
                    )
                ),

            ])

        elif target is not None:

            return None

        return scopes

    # --------------------------------------------------------
    # Atomic sliding window check and consume
    # --------------------------------------------------------

    def check_and_consume(
        self,
        tool_name,
        principal_id,
        target=None
    ):

        if not isinstance(tool_name, str):

            return RateLimitDecision(
                False,
                "INVALID_TOOL",
                "Tool name must be a string"
            )

        if tool_name not in self.known_tools:

            return RateLimitDecision(
                False,
                "UNKNOWN_TOOL",
                "Tool is not registered"
            )

        if (
            not isinstance(principal_id, str)
            or not PRINCIPAL_PATTERN.fullmatch(principal_id)
        ):

            return RateLimitDecision(
                False,
                "INVALID_PRINCIPAL",
                "Principal identifier is invalid"
            )

        scopes = self._build_scopes(
            tool_name,
            principal_id,
            target
        )

        if scopes is None:

            return RateLimitDecision(
                False,
                "INVALID_TARGET",
                "Network target is invalid or unexpected"
            )

        now = self.clock()

        prepared = []

        # All checks and quota consumption are atomic.
        with self._lock:

            for scope_name, key in scopes:

                rule = self.limits[scope_name]

                maximum = rule["max_calls"]

                window = rule["window_seconds"]

                events = self._events.get(key)

                if events is None:
                    events = deque()

                while (
                    events
                    and now - events[0] >= window
                ):

                    events.popleft()

                if not events:

                    self._events.pop(key, None)

                elif len(events) >= maximum:

                    retry_after = math.ceil(
                        events[0] + window - now
                    )

                    return RateLimitDecision(
                        False,
                        "RATE_LIMIT_EXCEEDED",
                        "Rate limit exceeded",
                        max(1, retry_after),
                        0,
                        scope_name
                    )

                prepared.append((
                    key,
                    rule
                ))

            # Only consume after every scope passes.
            remaining_values = []

            for key, rule in prepared:

                events = self._events.setdefault(
                    key,
                    deque()
                )

                events.append(now)

                remaining_values.append(
                    rule["max_calls"] - len(events)
                )

            return RateLimitDecision(
                True,
                "RATE_LIMIT_ALLOWED",
                "Request accepted by rate limiter",
                0,
                min(remaining_values),
                None
            )
