"""Local, read-only snapshot of the four accepted LogHub release files."""
import hashlib
import json
from copy import deepcopy
from pathlib import Path

from jsonschema import Draft202012Validator


ROOT = Path(__file__).resolve().parents[2]
DATA_SCOPE = "loghub_release_sanitized_v1"
RELEASE = ROOT / "data/itops_v1/processed" / DATA_SCOPE
MANIFEST = ROOT / "data/itops_v1/manifests/loghub_release_sanitization_v1.json"
ACCEPTANCE = ROOT / "reports/itops_v1/c23d11d3_3_unified_quality_acceptance.json"
REGISTRY = ROOT / "docs/itops/itops_tools_v1.1.json"
SOURCES = ("Linux", "OpenSSH", "OpenStack", "Apache")


class ReleaseIntegrityError(ValueError):
    """The release does not match its accepted identity."""


def _index_dataset(source, contents, manifest, accepted):
    digest = hashlib.sha256(contents).hexdigest()
    if (accepted["status"] != "PASS" or
            digest != accepted["sha256"] or digest != manifest["output_sha256"]):
        raise ReleaseIntegrityError(f"{source}: release digest mismatch")

    records = {}
    for row, line in enumerate(contents.splitlines(), 1):
        record = json.loads(line)
        nested = record["source_fields"]
        if (record["source"] != "LogHub" or record["source_dataset"] != source or
                type(record["line_id"]) is not int or record["line_id"] != row or
                nested["LineId"] != str(row) or
                record["record_id"] != f"loghub:{source}:{row:06d}" or
                record["event_id"] != nested["EventId"]):
            raise ReleaseIntegrityError(f"{source}: inconsistent identifiers at row {row}")
        records[row] = record
    if not len(records) == manifest["records"] == accepted["records"] == 2000:
        raise ReleaseIntegrityError(f"{source}: release count mismatch")
    return records, digest


class ReleaseLogHubBackend:
    execution_mode = "release_loghub_local_read_only"
    SAFE_TOOLS = frozenset({"search_logs", "get_log_event"})

    def __init__(self):
        manifest = json.loads(MANIFEST.read_bytes())
        accepted = json.loads(ACCEPTANCE.read_bytes())
        if accepted["status"] != "PASS":
            raise ReleaseIntegrityError("Release acceptance required")
        registry = json.loads(REGISTRY.read_bytes())
        self._validators = {
            tool["name"]: Draft202012Validator(tool["parameters"])
            for tool in registry["tools"] if tool["name"] in self.SAFE_TOOLS
        }
        self._records = {}
        self._digests = {}
        for source in SOURCES:
            contents = (RELEASE / f"{source}.jsonl").read_bytes()
            self._records[source], self._digests[source] = _index_dataset(
                source, contents, manifest["datasets"][source], accepted["datasets"][source]
            )

    def execute(self, tool_name, arguments):
        if tool_name not in self.SAFE_TOOLS:
            raise ValueError("Tool outside release allowlist")
        if not self._validators[tool_name].is_valid(arguments):
            raise ValueError("Invalid release tool parameters")
        source = arguments["source"]
        records = self._records[source]
        if tool_name == "get_log_event":
            line_id = int(arguments["line_id"])
            record = records.get(line_id)
            result = {"source": source, "line_id": line_id, "found": record is not None,
                      "record": deepcopy(record)}
        else:
            matches = self._search(records, arguments)
            result = {"source": source, "query": arguments["query"],
                      "count": len(matches), "records": matches}
        return {"backend": "ReleaseLogHubBackend", "data_scope": DATA_SCOPE,
                "synthetic": False, "source_dataset": source,
                "sha256": self._digests[source], "result": result}

    @staticmethod
    def _search(records, arguments):
        query = arguments["query"].casefold()
        service = arguments.get("service")
        event_id = arguments.get("event_id")
        matches = []
        for record in records.values():
            if service is not None and service not in (record["service"], record["component"]):
                continue
            if event_id is not None and record["event_id"] != event_id:
                continue
            if any(query in record[key].casefold() for key in
                   ("raw_log", "content", "event_template", "event_id")):
                matches.append(deepcopy(record))
                if len(matches) == arguments.get("limit", 20):
                    break
        return matches
