"""
CallTune Stage 3D-A: in-memory synthetic read-only backend.

This module deliberately performs no filesystem, network, shell, ticket,
or production-system operations. All returned records are fixed synthetic
fixtures for local integration testing.
"""
from copy import deepcopy


class SyntheticBackendError(RuntimeError):
    """Base error for synthetic backend operations."""


class UnsupportedSyntheticTool(SyntheticBackendError):
    """Raised when a tool is outside the Stage 3D-A execution allowlist."""


class SyntheticBackend:
    SAFE_TOOLS = frozenset({
        "search_logs",
        "get_log_event",
        "get_runbook",
        "get_server_status",
    })

    SERVER_ALLOWLIST = frozenset({
        "demo-linux-01",
        "demo-openstack-01",
    })

    def __init__(self):
        # Synthetic fixtures only. These are not real host or customer logs.
        self._logs = {
            "Linux": [
                {
                    "source": "Linux",
                    "line_id": 1,
                    "event_id": "E10001",
                    "timestamp": "2026-11-23T08:12:14Z",
                    "service": "sshd",
                    "level": "warning",
                    "message": (
                        "Failed password for invalid user demo "
                        "from 192.0.2.44 port 51234 ssh2"
                    ),
                    "synthetic": True,
                },
                {
                    "source": "Linux",
                    "line_id": 2,
                    "event_id": "E10002",
                    "timestamp": "2026-11-23T08:14:02Z",
                    "service": "sshd",
                    "level": "info",
                    "message": (
                        "Accepted publickey for ops from "
                        "192.0.2.10 port 50222 ssh2"
                    ),
                    "synthetic": True,
                },
                {
                    "source": "Linux",
                    "line_id": 3,
                    "event_id": "E10003",
                    "timestamp": "2026-11-23T08:16:30Z",
                    "service": "systemd",
                    "level": "info",
                    "message": "Started OpenSSH server daemon",
                    "synthetic": True,
                },
            ],
            "OpenSSH": [
                {
                    "source": "OpenSSH",
                    "line_id": 1,
                    "event_id": "E20001",
                    "timestamp": "2026-11-23T09:01:10Z",
                    "service": "sshd",
                    "level": "warning",
                    "message": (
                        "Authentication failure for user demo "
                        "from 198.51.100.31"
                    ),
                    "synthetic": True,
                },
                {
                    "source": "OpenSSH",
                    "line_id": 2,
                    "event_id": "E20002",
                    "timestamp": "2026-11-23T09:03:45Z",
                    "service": "sshd",
                    "level": "info",
                    "message": "Connection closed by authenticating user demo",
                    "synthetic": True,
                },
            ],
            "OpenStack": [
                {
                    "source": "OpenStack",
                    "line_id": 1,
                    "event_id": "E30001",
                    "timestamp": "2026-11-23T10:20:00Z",
                    "service": "nova-compute",
                    "level": "warning",
                    "message": "Synthetic compute service heartbeat delayed",
                    "synthetic": True,
                },
            ],
            "Apache": [
                {
                    "source": "Apache",
                    "line_id": 1,
                    "event_id": "E40001",
                    "timestamp": "2026-11-23T11:05:00Z",
                    "service": "apache2",
                    "level": "error",
                    "message": "Synthetic HTTP 503 response from test endpoint",
                    "synthetic": True,
                },
            ],
        }

        self._runbooks = {
            ("linux", "ssh_authentication_failure"): {
                "platform": "linux",
                "issue_type": "ssh_authentication_failure",
                "title": "SSH authentication failure - synthetic runbook",
                "steps": [
                    {
                        "step": 1,
                        "check": "Review SSH service state",
                        "suggested_command": "systemctl status ssh",
                        "evidence": "Service active/inactive state and recent status",
                    },
                    {
                        "step": 2,
                        "check": "Review authentication logs",
                        "suggested_command": "journalctl -u ssh --since '-30 min'",
                        "evidence": "Authentication failures and timestamps",
                    },
                    {
                        "step": 3,
                        "check": "Review effective SSH access settings",
                        "suggested_command": "sshd -T",
                        "evidence": "Effective authentication and access directives",
                    },
                ],
                "execution_note": "Commands are suggestions only; none were executed.",
                "synthetic": True,
            },
            ("openssh", "ssh_invalid_user"): {
                "platform": "openssh",
                "issue_type": "ssh_invalid_user",
                "title": "OpenSSH invalid-user investigation - synthetic runbook",
                "steps": [
                    {
                        "step": 1,
                        "check": "Identify invalid-user events",
                        "suggested_command": "journalctl -u ssh",
                        "evidence": "Event timestamps and source addresses",
                    },
                    {
                        "step": 2,
                        "check": "Check account provisioning records",
                        "suggested_command": "getent passwd <account>",
                        "evidence": "Whether the account exists in the local identity source",
                    },
                ],
                "execution_note": "Commands are suggestions only; none were executed.",
                "synthetic": True,
            },
            ("linux", "linux_service_failure"): {
                "platform": "linux",
                "issue_type": "linux_service_failure",
                "title": "Linux service failure - synthetic runbook",
                "steps": [
                    {
                        "step": 1,
                        "check": "Inspect service state",
                        "suggested_command": "systemctl status <service>",
                        "evidence": "Unit state and exit status",
                    },
                    {
                        "step": 2,
                        "check": "Inspect recent service logs",
                        "suggested_command": "journalctl -u <service> -n 100",
                        "evidence": "Recent errors and restart events",
                    },
                ],
                "execution_note": "Commands are suggestions only; none were executed.",
                "synthetic": True,
            },
            ("linux", "disk_usage_high"): {
                "platform": "linux",
                "issue_type": "disk_usage_high",
                "title": "High disk usage - synthetic runbook",
                "steps": [
                    {
                        "step": 1,
                        "check": "Review filesystem capacity",
                        "suggested_command": "df -h",
                        "evidence": "Filesystem usage and available capacity",
                    },
                    {
                        "step": 2,
                        "check": "Identify large directories",
                        "suggested_command": "du -xhd1 /var",
                        "evidence": "Directory-level disk consumption",
                    },
                ],
                "execution_note": "Commands are suggestions only; none were executed.",
                "synthetic": True,
            },
            ("network", "dns_resolution_failure"): {
                "platform": "network",
                "issue_type": "dns_resolution_failure",
                "title": "DNS resolution failure - synthetic runbook",
                "steps": [
                    {
                        "step": 1,
                        "check": "Review resolver configuration",
                        "suggested_command": "cat /etc/resolv.conf",
                        "evidence": "Configured resolver addresses and search domains",
                    },
                    {
                        "step": 2,
                        "check": "Review resolver service logs",
                        "suggested_command": "resolvectl status",
                        "evidence": "Resolver state and configured DNS servers",
                    },
                ],
                "execution_note": "Commands are suggestions only; none were executed.",
                "synthetic": True,
            },
        }

        self._servers = {
            "demo-linux-01": {
                "cpu": {"usage_percent": 37.5},
                "memory": {"used_percent": 61.2, "available_gb": 6.2},
                "disk": {"used_percent": 72.1, "free_gb": 41.3},
                "network": {"rx_mbps": 12.4, "tx_mbps": 4.1},
                "uptime": {"seconds": 864000},
                "services": [
                    {"name": "sshd", "status": "active"},
                    {"name": "systemd-journald", "status": "active"},
                ],
            },
            "demo-openstack-01": {
                "cpu": {"usage_percent": 48.3},
                "memory": {"used_percent": 69.4, "available_gb": 12.8},
                "disk": {"used_percent": 55.7, "free_gb": 180.0},
                "network": {"rx_mbps": 28.1, "tx_mbps": 19.6},
                "uptime": {"seconds": 1209600},
                "services": [
                    {"name": "nova-compute", "status": "active"},
                    {"name": "neutron-agent", "status": "active"},
                ],
            },
        }

    def execute(self, tool_name, arguments):
        if tool_name not in self.SAFE_TOOLS:
            raise UnsupportedSyntheticTool(
                "Tool is not enabled in the Stage 3D-A synthetic backend"
            )
        if not isinstance(arguments, dict):
            raise SyntheticBackendError("Arguments must be an object")

        handler = {
            "search_logs": self._search_logs,
            "get_log_event": self._get_log_event,
            "get_runbook": self._get_runbook,
            "get_server_status": self._get_server_status,
        }[tool_name]

        result = handler(arguments)
        return {
            "backend": "SyntheticBackend",
            "data_scope": "in_memory_synthetic_fixtures",
            "synthetic": True,
            "result": result,
        }

    def _search_logs(self, arguments):
        source = arguments["source"]
        query = arguments["query"].casefold()
        event_id = arguments.get("event_id")
        service = arguments.get("service")
        limit = arguments.get("limit", 20)

        records = []
        for record in self._logs.get(source, []):
            if query not in record["message"].casefold() and query not in record["event_id"].casefold():
                continue
            if event_id is not None and record["event_id"] != event_id:
                continue
            if service is not None and record["service"] != service:
                continue
            records.append(deepcopy(record))
            if len(records) >= limit:
                break

        return {
            "source": source,
            "query": arguments["query"],
            "count": len(records),
            "records": records,
        }

    def _get_log_event(self, arguments):
        source = arguments["source"]
        line_id = arguments["line_id"]
        for record in self._logs.get(source, []):
            if record["line_id"] == line_id:
                return {
                    "found": True,
                    "source": source,
                    "line_id": line_id,
                    "record": deepcopy(record),
                }
        return {
            "found": False,
            "source": source,
            "line_id": line_id,
            "record": None,
        }

    def _get_runbook(self, arguments):
        key = (arguments["platform"], arguments["issue_type"])
        runbook = self._runbooks.get(key)
        return {
            "found": runbook is not None,
            "platform": arguments["platform"],
            "issue_type": arguments["issue_type"],
            "runbook": deepcopy(runbook) if runbook is not None else None,
        }

    def _get_server_status(self, arguments):
        server_id = arguments["server_id"]

        # Defense in depth: backend-level exact allowlist, independent of policy.
        if server_id not in self.SERVER_ALLOWLIST:
            raise SyntheticBackendError("Server is not in the synthetic backend allowlist")

        status = self._servers.get(server_id)
        if status is None:
            raise SyntheticBackendError("Synthetic server fixture is unavailable")

        requested = arguments.get("components")
        selected = list(status.keys()) if requested is None else requested

        return {
            "server_id": server_id,
            "components": {
                component: deepcopy(status[component])
                for component in selected
            },
        }
