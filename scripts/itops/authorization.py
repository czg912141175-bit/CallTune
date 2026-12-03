import ipaddress
import json
import re

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union


DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[2]
    / "config"
    / "itops_authorization_v1.json"
)


SERVER_ID_PATTERN = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
)

HOST_LABEL_PATTERN = re.compile(
    r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$"
)

NUMERIC_IP_PATTERN = re.compile(
    r"^[0-9.]+$"
)

DOCUMENTATION_NETWORKS = [
    ipaddress.ip_network("192.0.2.0/24"),
    ipaddress.ip_network("198.51.100.0/24"),
    ipaddress.ip_network("203.0.113.0/24"),
]


@dataclass(frozen=True)
class AuthorizationDecision:

    allowed: bool

    reason_code: str

    message: str

    normalized_value: Optional[str] = None

    def to_dict(self):

        return {
            "allowed": self.allowed,
            "reason_code": self.reason_code,
            "message": self.message,
            "normalized_value": self.normalized_value,
        }


def normalize_hostname(value):

    if not isinstance(value, str):
        return None

    if not value or len(value) > 253:
        return None

    if value != value.strip():
        return None

    if not value.isascii():
        return None

    if any(char.isspace() for char in value):
        return None

    if value.endswith("."):
        return None

    candidate = value.lower()

    labels = candidate.split(".")

    if len(labels) < 2:
        return None

    for label in labels:

        if not HOST_LABEL_PATTERN.fullmatch(label):
            return None

    if not re.fullmatch(r"[a-z]{2,63}", labels[-1]):
        return None

    return candidate


class AuthorizationConfigError(RuntimeError):
    pass


class AuthorizationEngine:

    def __init__(
        self,
        config_path: Optional[Union[str, Path]] = None
    ):

        self.config_path = (
            Path(config_path)
            if config_path is not None
            else DEFAULT_CONFIG_PATH
        )

        if not self.config_path.is_file():

            raise AuthorizationConfigError(
                "Authorization configuration not found"
            )

        try:

            self.config = json.loads(
                self.config_path.read_text(
                    encoding="utf-8-sig"
                )
            )

        except Exception as exc:

            raise AuthorizationConfigError(
                "Unable to load authorization configuration"
            ) from exc

        self._validate_config()

        server_access = self.config["server_access"]

        network_access = self.config["network_access"]

        self.server_allowlist = frozenset(
            server_access["server_allowlist"]
        )

        self.hostname_allowlist = frozenset(
            network_access["hostname_allowlist"]
        )

        self.ipv4_allowlist = frozenset(
            network_access["ipv4_allowlist"]
        )

        self.default_decision = (
            self.config["default_decision"]
        )

        self.dns_resolution_enabled = False

        self.network_execution_enabled = False

    def _validate_config(self):

        config = self.config

        if not isinstance(config, dict):

            raise AuthorizationConfigError(
                "Configuration root must be an object"
            )

        if config.get("config_version") != "1.0":

            raise AuthorizationConfigError(
                "Unsupported configuration version"
            )

        if config.get("environment") != "local_test":

            raise AuthorizationConfigError(
                "Only local_test environment is supported"
            )

        if config.get("default_decision") != "deny":

            raise AuthorizationConfigError(
                "Default decision must be deny"
            )

        # ----------------------------------------------------
        # Server allowlist
        # ----------------------------------------------------

        server = config.get("server_access")

        if not isinstance(server, dict):

            raise AuthorizationConfigError(
                "Invalid server access configuration"
            )

        if server.get("match_mode") != "exact":

            raise AuthorizationConfigError(
                "Server matching must be exact"
            )

        if server.get("synthetic_identifiers_only") is not True:

            raise AuthorizationConfigError(
                "Synthetic server identifiers required"
            )

        servers = server.get("server_allowlist")

        if not isinstance(servers, list):

            raise AuthorizationConfigError(
                "Invalid server allowlist"
            )

        if len(servers) != len(set(servers)):

            raise AuthorizationConfigError(
                "Duplicate server identifiers"
            )

        for item in servers:

            if not isinstance(item, str):

                raise AuthorizationConfigError(
                    "Invalid server identifier"
                )

            if not SERVER_ID_PATTERN.fullmatch(item):

                raise AuthorizationConfigError(
                    "Malformed server identifier"
                )

            if not item.startswith("demo-"):

                raise AuthorizationConfigError(
                    "Non-synthetic server identifier rejected"
                )

        # ----------------------------------------------------
        # Network allowlist
        # ----------------------------------------------------

        network = config.get("network_access")

        if not isinstance(network, dict):

            raise AuthorizationConfigError(
                "Invalid network access configuration"
            )

        if network.get("match_mode") != "exact":

            raise AuthorizationConfigError(
                "Network matching must be exact"
            )

        if network.get("allow_subdomains") is not False:

            raise AuthorizationConfigError(
                "Subdomain inheritance is prohibited"
            )

        if network.get("dns_resolution") != "disabled":

            raise AuthorizationConfigError(
                "DNS resolution must remain disabled"
            )

        if network.get("network_execution_enabled") is not False:

            raise AuthorizationConfigError(
                "Real network execution is prohibited"
            )

        if network.get("test_only") is not True:

            raise AuthorizationConfigError(
                "Test-only configuration required"
            )

        # Hostnames

        hosts = network.get("hostname_allowlist")

        if not isinstance(hosts, list):

            raise AuthorizationConfigError(
                "Invalid hostname allowlist"
            )

        if len(hosts) != len(set(hosts)):

            raise AuthorizationConfigError(
                "Duplicate hostname entries"
            )

        for host in hosts:

            normalized = normalize_hostname(host)

            if normalized != host:

                raise AuthorizationConfigError(
                    "Invalid or non-canonical hostname"
                )

            if not host.endswith(".invalid"):

                raise AuthorizationConfigError(
                    "Only synthetic .invalid hostnames allowed"
                )

        # IPv4 addresses

        addresses = network.get("ipv4_allowlist")

        if not isinstance(addresses, list):

            raise AuthorizationConfigError(
                "Invalid IPv4 allowlist"
            )

        if len(addresses) != len(set(addresses)):

            raise AuthorizationConfigError(
                "Duplicate IP addresses"
            )

        for value in addresses:

            try:

                address = ipaddress.ip_address(value)

            except ValueError as exc:

                raise AuthorizationConfigError(
                    "Invalid IP address in configuration"
                ) from exc

            if address.version != 4:

                raise AuthorizationConfigError(
                    "IPv4 only"
                )

            if str(address) != value:

                raise AuthorizationConfigError(
                    "Non-canonical IPv4 address"
                )

            if not any(
                address in network_range
                for network_range in DOCUMENTATION_NETWORKS
            ):

                raise AuthorizationConfigError(
                    "Non-documentation IP rejected in local test mode"
                )

        # ----------------------------------------------------
        # Global restrictions
        # ----------------------------------------------------

        restrictions = config.get("restrictions")

        if not isinstance(restrictions, dict):

            raise AuthorizationConfigError(
                "Invalid security restrictions"
            )

        required_true = [
            "deny_by_default",
            "reject_unlisted_servers",
            "reject_unlisted_targets",
            "reject_url_syntax",
            "reject_host_port_syntax",
            "reject_wildcards",
        ]

        for key in required_true:

            if restrictions.get(key) is not True:

                raise AuthorizationConfigError(
                    f"Required security restriction disabled: {key}"
                )

        if restrictions.get("arbitrary_shell_execution") is not False:

            raise AuthorizationConfigError(
                "Arbitrary shell execution must remain disabled"
            )

        if restrictions.get("unrestricted_network_scanning") is not False:

            raise AuthorizationConfigError(
                "Unrestricted network scanning must remain disabled"
            )

    # ========================================================
    # Server authorization
    # ========================================================

    def authorize_server(self, server_id):

        if not isinstance(server_id, str):

            return AuthorizationDecision(
                False,
                "INVALID_SERVER_ID",
                "Server ID must be a string"
            )

        if not server_id or not SERVER_ID_PATTERN.fullmatch(server_id):

            return AuthorizationDecision(
                False,
                "INVALID_SERVER_ID",
                "Server ID format is invalid"
            )

        if server_id not in self.server_allowlist:

            return AuthorizationDecision(
                False,
                "SERVER_NOT_ALLOWLISTED",
                "Server is not authorized"
            )

        return AuthorizationDecision(
            True,
            "SERVER_ALLOWED",
            "Server authorization granted",
            server_id
        )

    # ========================================================
    # Network target authorization
    # No DNS resolution and no network requests.
    # ========================================================

    def authorize_network_target(self, target):

        if not isinstance(target, str):

            return AuthorizationDecision(
                False,
                "INVALID_TARGET",
                "Target must be a string"
            )

        if not target or len(target) > 253:

            return AuthorizationDecision(
                False,
                "INVALID_TARGET",
                "Target length is invalid"
            )

        if target != target.strip():

            return AuthorizationDecision(
                False,
                "INVALID_TARGET",
                "Leading or trailing whitespace is prohibited"
            )

        if any(char.isspace() for char in target):

            return AuthorizationDecision(
                False,
                "INVALID_TARGET",
                "Whitespace is prohibited"
            )

        if "*" in target:

            return AuthorizationDecision(
                False,
                "WILDCARD_NOT_ALLOWED",
                "Wildcard targets are prohibited"
            )

        if any(
            char in target
            for char in ("/", "\\", "?", "#", "@")
        ):

            return AuthorizationDecision(
                False,
                "URL_SYNTAX_NOT_ALLOWED",
                "URL syntax is prohibited"
            )

        # ----------------------------------------------------
        # Try IP parsing first
        # ----------------------------------------------------

        try:

            address = ipaddress.ip_address(target)

        except ValueError:

            address = None

        if address is not None:

            if address.version != 4:

                return AuthorizationDecision(
                    False,
                    "IPV6_NOT_SUPPORTED",
                    "Only IPv4 targets are supported"
                )

            normalized = str(address)

            if normalized not in self.ipv4_allowlist:

                return AuthorizationDecision(
                    False,
                    "TARGET_NOT_ALLOWLISTED",
                    "IPv4 target is not authorized",
                    normalized
                )

            return AuthorizationDecision(
                True,
                "TARGET_ALLOWED",
                "IPv4 target authorization granted",
                normalized
            )

        # ----------------------------------------------------
        # Reject host:port and malformed IPv6
        # ----------------------------------------------------

        if ":" in target:

            return AuthorizationDecision(
                False,
                "PORT_OR_IPV6_NOT_ALLOWED",
                "Port syntax and unsupported IPv6 are prohibited"
            )

        # Reject malformed numeric IPv4
        if NUMERIC_IP_PATTERN.fullmatch(target):

            return AuthorizationDecision(
                False,
                "INVALID_IP_ADDRESS",
                "Malformed IPv4 address"
            )

        # ----------------------------------------------------
        # Hostname validation
        # ----------------------------------------------------

        normalized = normalize_hostname(target)

        if normalized is None:

            return AuthorizationDecision(
                False,
                "INVALID_HOSTNAME",
                "Hostname format is invalid"
            )

        if normalized not in self.hostname_allowlist:

            return AuthorizationDecision(
                False,
                "TARGET_NOT_ALLOWLISTED",
                "Hostname is not authorized",
                normalized
            )

        return AuthorizationDecision(
            True,
            "TARGET_ALLOWED",
            "Hostname authorization granted",
            normalized
        )
