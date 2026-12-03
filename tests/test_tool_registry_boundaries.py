import json
import re
import sys
from pathlib import Path

REGISTRY = Path("docs/itops/itops_tools_v1.1.json")

if not REGISTRY.is_file():
    raise FileNotFoundError(REGISTRY)

data = json.loads(REGISTRY.read_text(encoding="utf-8"))

assert data["registry_version"] == "1.1"

TOOLS = {t["name"]: t for t in data["tools"]}
POLICIES = data["execution_policy"]

SUPPORTED_KEYWORDS = {
    "type", "enum", "properties", "required",
    "additionalProperties", "items",
    "minLength", "maxLength", "pattern",
    "minimum", "maximum", "minItems",
    "maxItems", "uniqueItems", "default",
    "description"
}


def inspect_schema(schema, path="$"):
    unknown = set(schema) - SUPPORTED_KEYWORDS

    if unknown:
        raise ValueError(
            f"Unsupported JSON Schema keywords at {path}: {unknown}"
        )

    for name, spec in schema.get("properties", {}).items():
        inspect_schema(spec, f"{path}.{name}")

    if isinstance(schema.get("items"), dict):
        inspect_schema(schema["items"], f"{path}.items")


for tool_name, tool in TOOLS.items():
    inspect_schema(
        tool["parameters"],
        tool_name
    )


def type_matches(value, expected):

    if expected == "object":
        return isinstance(value, dict)

    if expected == "array":
        return isinstance(value, list)

    if expected == "string":
        return isinstance(value, str)

    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)

    if expected == "number":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
        )

    if expected == "boolean":
        return isinstance(value, bool)

    if expected == "null":
        return value is None

    raise ValueError(f"Unsupported type: {expected}")


def validate_schema(schema, value, path="$"):

    errors = []

    expected = schema.get("type")

    if expected and not type_matches(value, expected):
        return [
            f"{path}: expected {expected}, got {type(value).__name__}"
        ]

    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: value not in enum")

    if isinstance(value, str):

        if len(value) < schema.get("minLength", 0):
            errors.append(f"{path}: below minLength")

        if len(value) > schema.get("maxLength", float("inf")):
            errors.append(f"{path}: exceeds maxLength")

        pattern = schema.get("pattern")

        if pattern and not re.search(pattern, value):
            errors.append(f"{path}: pattern mismatch")

    if isinstance(value, bool):
        pass

    elif isinstance(value, (int, float)):

        if value < schema.get("minimum", float("-inf")):
            errors.append(f"{path}: below minimum")

        if value > schema.get("maximum", float("inf")):
            errors.append(f"{path}: exceeds maximum")

    if isinstance(value, list):

        if len(value) < schema.get("minItems", 0):
            errors.append(f"{path}: below minItems")

        if len(value) > schema.get("maxItems", float("inf")):
            errors.append(f"{path}: exceeds maxItems")

        if schema.get("uniqueItems"):

            serialized = [
                json.dumps(x, sort_keys=True)
                for x in value
            ]

            if len(serialized) != len(set(serialized)):
                errors.append(f"{path}: duplicate array items")

        item_schema = schema.get("items")

        if item_schema:
            for index, item in enumerate(value):
                errors.extend(
                    validate_schema(
                        item_schema,
                        item,
                        f"{path}[{index}]"
                    )
                )

    if isinstance(value, dict):

        required = schema.get("required", [])

        for field in required:
            if field not in value:
                errors.append(f"{path}: missing required field {field}")

        properties = schema.get("properties", {})

        if schema.get("additionalProperties") is False:

            for field in value:
                if field not in properties:
                    errors.append(
                        f"{path}: unexpected property {field}"
                    )

        for field, field_value in value.items():

            if field in properties:
                errors.extend(
                    validate_schema(
                        properties[field],
                        field_value,
                        f"{path}.{field}"
                    )
                )

    return errors


def validate_payload(tool_name, payload):

    tool = TOOLS[tool_name]

    errors = validate_schema(
        tool["parameters"],
        payload,
        tool_name
    )

    # Cross-field execution policy:
    # TCP connection diagnostics require an explicit port.

    if tool_name == "run_network_diagnostic":

        policy = POLICIES[tool_name]
        constraints = policy.get("constraints", {})

        if (
            constraints.get("tcp_connect_requires_port") is True
            and payload.get("test_type") == "tcp_connect"
            and "port" not in payload
        ):
            errors.append(
                "execution_policy: tcp_connect requires port"
            )

    return errors


cases = []


def add(name, tool, payload, expected=True):
    cases.append((name, tool, payload, expected))


# --------------------------------------------------
# 1. search_logs
# --------------------------------------------------

base = {
    "source": "Linux",
    "query": "authentication failure"
}

add("search_logs valid", "search_logs", base)
add("search_logs missing query", "search_logs",
    {"source": "Linux"}, False)
add("search_logs invalid source", "search_logs",
    {"source": "Windows", "query": "error"}, False)
add("search_logs empty query", "search_logs",
    {"source": "Linux", "query": ""}, False)
add("search_logs query length 256", "search_logs",
    {"source": "Linux", "query": "a" * 256})
add("search_logs query length 257", "search_logs",
    {"source": "Linux", "query": "a" * 257}, False)
add("search_logs valid event ID", "search_logs",
    {**base, "event_id": "E18"})
add("search_logs invalid event ID", "search_logs",
    {**base, "event_id": "E-18"}, False)
add("search_logs service length 128", "search_logs",
    {**base, "service": "a" * 128})
add("search_logs service length 129", "search_logs",
    {**base, "service": "a" * 129}, False)
add("search_logs limit 1", "search_logs",
    {**base, "limit": 1})
add("search_logs limit 100", "search_logs",
    {**base, "limit": 100})
add("search_logs limit 0", "search_logs",
    {**base, "limit": 0}, False)
add("search_logs limit 101", "search_logs",
    {**base, "limit": 101}, False)


# --------------------------------------------------
# 2. get_log_event
# --------------------------------------------------

base = {"source": "Linux", "line_id": 1}

add("get_log_event valid", "get_log_event", base)
add("get_log_event missing line_id", "get_log_event",
    {"source": "Linux"}, False)
add("get_log_event line_id zero", "get_log_event",
    {"source": "Linux", "line_id": 0}, False)
add("get_log_event boolean line_id", "get_log_event",
    {"source": "Linux", "line_id": True}, False)
add("get_log_event float line_id", "get_log_event",
    {"source": "Linux", "line_id": 1.5}, False)
add("get_log_event invalid source", "get_log_event",
    {"source": "Windows", "line_id": 1}, False)


# --------------------------------------------------
# 3. get_server_status
# --------------------------------------------------

base = {"server_id": "server-001"}

add("get_server_status valid", "get_server_status", base)
add("server components valid", "get_server_status",
    {**base, "components": ["cpu", "disk"]})
add("server ID empty", "get_server_status",
    {"server_id": ""}, False)
add("server ID length 64", "get_server_status",
    {"server_id": "a" * 64})
add("server ID length 65", "get_server_status",
    {"server_id": "a" * 65}, False)
add("server invalid component", "get_server_status",
    {**base, "components": ["cpu", "unknown"]}, False)
add("server duplicate components", "get_server_status",
    {**base, "components": ["cpu", "cpu"]}, False)
add("server components wrong type", "get_server_status",
    {**base, "components": "cpu"}, False)


# --------------------------------------------------
# 4. run_network_diagnostic
# --------------------------------------------------

base = {
    "target": "host.example",
    "test_type": "ping"
}

add("network ping valid", "run_network_diagnostic", base)
add("network TCP with port", "run_network_diagnostic",
    {"target": "host.example", "test_type": "tcp_connect", "port": 443})
add("network TCP missing port", "run_network_diagnostic",
    {"target": "host.example", "test_type": "tcp_connect"}, False)
add("network target empty", "run_network_diagnostic",
    {"target": "", "test_type": "ping"}, False)
add("network target length 253", "run_network_diagnostic",
    {"target": "a" * 253, "test_type": "ping"})
add("network target length 254", "run_network_diagnostic",
    {"target": "a" * 254, "test_type": "ping"}, False)
add("network invalid test type", "run_network_diagnostic",
    {"target": "host.example", "test_type": "scan"}, False)
add("network port 1", "run_network_diagnostic",
    {"target": "host.example", "test_type": "tcp_connect", "port": 1})
add("network port 65535", "run_network_diagnostic",
    {"target": "host.example", "test_type": "tcp_connect", "port": 65535})
add("network port 0", "run_network_diagnostic",
    {"target": "host.example", "test_type": "tcp_connect", "port": 0}, False)
add("network port 65536", "run_network_diagnostic",
    {"target": "host.example", "test_type": "tcp_connect", "port": 65536}, False)
add("network count 1", "run_network_diagnostic",
    {**base, "count": 1})
add("network count 5", "run_network_diagnostic",
    {**base, "count": 5})
add("network count 0", "run_network_diagnostic",
    {**base, "count": 0}, False)
add("network count 6", "run_network_diagnostic",
    {**base, "count": 6}, False)
add("network timeout 1", "run_network_diagnostic",
    {**base, "timeout_seconds": 1})
add("network timeout 15", "run_network_diagnostic",
    {**base, "timeout_seconds": 15})
add("network timeout 0", "run_network_diagnostic",
    {**base, "timeout_seconds": 0}, False)
add("network timeout 16", "run_network_diagnostic",
    {**base, "timeout_seconds": 16}, False)


# --------------------------------------------------
# 5. get_alert_details
# --------------------------------------------------

base = {"alert_id": "alert-001"}

add("get_alert_details valid", "get_alert_details", base)
add("alert ID empty", "get_alert_details",
    {"alert_id": ""}, False)
add("alert ID length 64", "get_alert_details",
    {"alert_id": "a" * 64})
add("alert ID length 65", "get_alert_details",
    {"alert_id": "a" * 65}, False)
add("alert evidence boolean", "get_alert_details",
    {**base, "include_evidence": False})
add("alert evidence wrong type", "get_alert_details",
    {**base, "include_evidence": "true"}, False)


# --------------------------------------------------
# 6. get_runbook
# --------------------------------------------------

base = {"platform": "linux", "issue_type": "unknown"}

add("get_runbook valid", "get_runbook", base)
add("runbook invalid platform", "get_runbook",
    {"platform": "windows", "issue_type": "unknown"}, False)
add("runbook invalid issue", "get_runbook",
    {"platform": "linux", "issue_type": "invalid_issue"}, False)
add("runbook missing issue", "get_runbook",
    {"platform": "linux"}, False)


# --------------------------------------------------
# 7. create_ticket
# --------------------------------------------------

base = {
    "title": "Synthetic test incident",
    "description": "Synthetic boundary test",
    "severity": "low",
    "category": "other",
    "evidence_refs": ["evidence-001"]
}

add("create_ticket valid", "create_ticket", base)
add("ticket title empty", "create_ticket",
    {**base, "title": ""}, False)
add("ticket title length 200", "create_ticket",
    {**base, "title": "a" * 200})
add("ticket title length 201", "create_ticket",
    {**base, "title": "a" * 201}, False)
add("ticket description empty", "create_ticket",
    {**base, "description": ""}, False)
add("ticket description length 2000", "create_ticket",
    {**base, "description": "a" * 2000})
add("ticket description length 2001", "create_ticket",
    {**base, "description": "a" * 2001}, False)
add("ticket invalid severity", "create_ticket",
    {**base, "severity": "urgent"}, False)
add("ticket invalid category", "create_ticket",
    {**base, "category": "database"}, False)
add("ticket missing evidence", "create_ticket",
    {k: v for k, v in base.items() if k != "evidence_refs"}, False)
add("ticket empty evidence reference", "create_ticket",
    {**base, "evidence_refs": [""]}, False)
add("ticket 20 unique evidence refs", "create_ticket",
    {**base, "evidence_refs": [f"evidence-{i}" for i in range(20)]})
add("ticket 21 evidence refs", "create_ticket",
    {**base, "evidence_refs": [f"evidence-{i}" for i in range(21)]}, False)
add("ticket duplicate evidence refs", "create_ticket",
    {**base, "evidence_refs": ["evidence-001", "evidence-001"]}, False)


# --------------------------------------------------
# 8. update_ticket
# --------------------------------------------------

base = {"ticket_id": "ticket-001", "status": "open"}

add("update_ticket valid", "update_ticket", base)
add("update_ticket empty ID", "update_ticket",
    {"ticket_id": "", "status": "open"}, False)
add("update_ticket ID length 64", "update_ticket",
    {"ticket_id": "a" * 64, "status": "open"})
add("update_ticket ID length 65", "update_ticket",
    {"ticket_id": "a" * 65, "status": "open"}, False)
add("update_ticket invalid status", "update_ticket",
    {**base, "status": "deleted"}, False)
add("update_ticket missing status", "update_ticket",
    {"ticket_id": "ticket-001"}, False)
add("update_ticket comment empty", "update_ticket",
    {**base, "comment": ""})
add("update_ticket comment length 1000", "update_ticket",
    {**base, "comment": "a" * 1000})
add("update_ticket comment length 1001", "update_ticket",
    {**base, "comment": "a" * 1001}, False)


# --------------------------------------------------
# 9. All tools reject unknown properties
# --------------------------------------------------

valid_payloads = {
    "search_logs": {"source": "Linux", "query": "error"},
    "get_log_event": {"source": "Linux", "line_id": 1},
    "get_server_status": {"server_id": "server-001"},
    "run_network_diagnostic": {"target": "host.example", "test_type": "ping"},
    "get_alert_details": {"alert_id": "alert-001"},
    "get_runbook": {"platform": "linux", "issue_type": "unknown"},
    "create_ticket": {
        "title": "Synthetic test incident",
        "description": "Synthetic boundary test",
        "severity": "low",
        "category": "other",
        "evidence_refs": ["evidence-001"]
    },
    "update_ticket": {"ticket_id": "ticket-001", "status": "open"}
}

for name, payload in valid_payloads.items():

    invalid = dict(payload)
    invalid["unexpected_parameter"] = "not_allowed"

    add(
        f"{name} rejects unknown property",
        name,
        invalid,
        False
    )


# --------------------------------------------------
# Test runner
# --------------------------------------------------

print("=" * 68)
print("CALLTUNE TOOL PARAMETER BOUNDARY TEST")
print("=" * 68)

passed = 0
failed = 0

for index, (name, tool, payload, expected) in enumerate(cases, 1):

    errors = validate_payload(tool, payload)

    actual = len(errors) == 0

    if actual == expected:

        passed += 1
        print(f"[PASS] {index:03d} {name}")

    else:

        failed += 1
        print(f"[FAIL] {index:03d} {name}")
        print("       Expected valid:", expected)
        print("       Actual valid:", actual)

        for error in errors:
            print("       ", error)


print("\n" + "=" * 68)
print("BOUNDARY TEST SUMMARY")
print("=" * 68)

print("Tools:", len(TOOLS))
print("Total cases:", len(cases))
print("Passed:", passed)
print("Failed:", failed)

print("\nScope:")
print("- JSON Schema parameter constraints")
print("- Required fields and data types")
print("- Enum and length boundaries")
print("- Numeric and array boundaries")
print("- TCP cross-field port requirement")
print("- Unknown property rejection")

print("\nNot tested:")
print("- Actual server allowlist enforcement")
print("- Actual network target authorization")
print("- Runtime rate limiting")
print("- Human approval workflow")
print("- Real backend execution")

if failed:
    print("\nBOUNDARY TEST: FAIL")
    sys.exit(1)

print("\nBOUNDARY TEST: PASS")
print("No real operations executed.")
print("=" * 68)
