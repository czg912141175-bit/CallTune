from pathlib import Path
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[2]

SOURCE_ROOT = ROOT / "data/itops_v1/interim"
OUTPUT_ROOT = ROOT / "data/itops_v1/processed/loghub_release_sanitized_v1"

MANIFEST_PATH = ROOT / "data/itops_v1/manifests/loghub_release_sanitization_v1.json"
EMBEDDED_PATH = OUTPUT_ROOT / "sanitization_manifest.json"

REPORT_PATH = ROOT / "reports/itops_v1/c23d11c2_field_delta_audit.json"

EXPECTED = {
    "Linux": 2000,
    "OpenSSH": 2000,
    "OpenStack": 2000,
    "Apache": 2000,
}

IPV4 = re.compile(
    r"(?<![\d.])"
    r"(?:25[0-5]|2[0-4]\d|1?\d?\d)"
    r"(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}"
    r"(?![\d.])"
)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_jsonl(path):
    records = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise RuntimeError(
                    f"Non-object record: {path.name}:{line_no}"
                )
            records.append(obj)
    return records

def source_ip_count(obj):
    if isinstance(obj, str):
        return len(IPV4.findall(obj))
    if isinstance(obj, dict):
        return sum(source_ip_count(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(source_ip_count(v) for v in obj)
    return 0

def preserve_non_ip_content(source, target):
    matches = list(IPV4.finditer(source))
    if not matches:
        return False

    segments = []
    last = 0

    for match in matches:
        segments.append(source[last:match.start()])
        last = match.end()

    segments.append(source[last:])

    cursor = 0

    for i, segment in enumerate(segments):

        if not segment:
            continue

        if i == 0:
            if not target.startswith(segment):
                return False
            cursor = len(segment)

        elif i == len(segments) - 1:
            if not target.endswith(segment):
                return False
            if target.rfind(segment) < cursor:
                return False

        else:
            pos = target.find(segment, cursor)

            if pos < 0:
                return False

            cursor = pos + len(segment)

    return not IPV4.search(target)

def compare_values(src, dst, path, state):

    if type(src) is not type(dst):
        state["structural_errors"] += 1
        return

    if isinstance(src, dict):

        if set(src.keys()) != set(dst.keys()):
            state["structural_errors"] += 1
            return

        for key in src:
            compare_values(
                src[key], dst[key],
                f"{path}.{key}", state
            )
        return

    if isinstance(src, list):

        if len(src) != len(dst):
            state["structural_errors"] += 1
            return

        for i, (a, b) in enumerate(zip(src, dst)):
            compare_values(
                a, b, f"{path}[{i}]", state
            )
        return

    if src == dst:
        return

    state["changed_values"] += 1

    if not isinstance(src, str) or not isinstance(dst, str):
        state["non_string_changes"] += 1
        return

    source_ips = len(IPV4.findall(src))

    if source_ips == 0:
        state["changes_without_source_ip"] += 1
        return

    if IPV4.search(dst):
        state["residual_ip_changes"] += 1
        return

    if not preserve_non_ip_content(src, dst):
        state["non_ip_content_changes"] += 1
        return

    state["valid_ip_redactions"] += source_ips

    normalized_path = re.sub(r"\[\d+\]", "[]", path)

    state["changed_fields"][normalized_path] = (
        state["changed_fields"].get(normalized_path, 0) + 1
    )

def audit_dataset(name, expected_records, metadata):

    print(f"\n--- {name} ---")

    source_hash = metadata["input_sha256"]
    output_hash = metadata["output_sha256"]

    candidates = list(SOURCE_ROOT.rglob(f"{name}.jsonl"))

    matches = [
        p for p in candidates
        if sha256(p) == source_hash
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"{name}: expected exactly one source hash match, "
            f"found {len(matches)}"
        )

    source_path = matches[0]
    output_path = OUTPUT_ROOT / f"{name}.jsonl"

    if not output_path.is_file():
        raise RuntimeError(f"Missing output: {name}")

    actual_output_hash = sha256(output_path)

    source = read_jsonl(source_path)
    output = read_jsonl(output_path)

    state = {
        "structural_errors": 0,
        "changed_values": 0,
        "non_string_changes": 0,
        "changes_without_source_ip": 0,
        "residual_ip_changes": 0,
        "non_ip_content_changes": 0,
        "valid_ip_redactions": 0,
        "changed_fields": {},
    }

    source_ips = sum(source_ip_count(x) for x in source)
    output_ips = sum(source_ip_count(x) for x in output)

    modified_records = 0

    if len(source) != len(output):
        raise RuntimeError(f"{name}: record count mismatch")

    for src, dst in zip(source, output):

        before = state["changed_values"]

        compare_values(src, dst, "$", state)

        if state["changed_values"] > before:
            modified_records += 1

    declared_replacements = (
        metadata.get("replacement_counts", {}).get("ipv4")
    )

    checks = {
        "source_hash_match": sha256(source_path) == source_hash,
        "output_hash_match": actual_output_hash == output_hash,
        "record_count_match": (
            len(source) == len(output) == expected_records
        ),
        "manifest_record_count_match": (
            metadata.get("records") == expected_records
        ),
        "structure_preserved": state["structural_errors"] == 0,
        "only_string_values_changed": state["non_string_changes"] == 0,
        "all_changes_contain_source_ip": (
            state["changes_without_source_ip"] == 0
        ),
        "non_ip_content_preserved": (
            state["non_ip_content_changes"] == 0
        ),
        "no_residual_ip_in_changed_values": (
            state["residual_ip_changes"] == 0
        ),
        "no_residual_ip_in_dataset": output_ips == 0,
        "modified_records_match": (
            modified_records == metadata.get("modified_records")
        ),
        "replacement_count_match": (
            source_ips == declared_replacements
        ),
    }

    print("Source records:", len(source))
    print("Output records:", len(output))
    print("Source IPv4 occurrences:", source_ips)
    print("Output IPv4 occurrences:", output_ips)
    print("Modified records:", modified_records)
    print("Valid IPv4 redactions:", state["valid_ip_redactions"])

    print("\n[FIELD CHANGE SUMMARY]")

    for field, count in sorted(state["changed_fields"].items()):
        print(f"{field}: {count}")

    for key, passed in checks.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {key}: {passed}")

    return {
        "status": "PASS" if all(checks.values()) else "REVIEW_REQUIRED",
        "checks": checks,
        "source_records": len(source),
        "output_records": len(output),
        "source_ipv4_occurrences": source_ips,
        "output_ipv4_occurrences": output_ips,
        "modified_records": modified_records,
        "valid_ip_redactions": state["valid_ip_redactions"],
        "changed_fields": state["changed_fields"],
        "structural_errors": state["structural_errors"],
        "non_string_changes": state["non_string_changes"],
        "changes_without_source_ip": state["changes_without_source_ip"],
        "non_ip_content_changes": state["non_ip_content_changes"],
        "residual_ip_changes": state["residual_ip_changes"],
    }

def main():

    manifest = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8-sig")
    )

    embedded = json.loads(
        EMBEDDED_PATH.read_text(encoding="utf-8-sig")
    )

    if manifest != embedded:
        raise RuntimeError("Manifest mismatch")

    results = {}
    overall = True

    for name, count in EXPECTED.items():

        result = audit_dataset(
            name, count, manifest["datasets"][name]
        )

        results[name] = result

        if result["status"] != "PASS":
            overall = False

    report = {
        "audit": "C2.3D.11C.2",
        "status": "PASS" if overall else "REVIEW_REQUIRED",
        "manifest_consistency": True,
        "datasets": results,
        "source_data_modified": False,
        "output_data_modified": False,
        "model_inference": False,
        "network_operations": False,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 72)
    print("C2.3D.11C.2 FIELD DELTA AUDIT")
    print("=" * 72)
    print("Datasets:", len(results))
    print("Status:", report["status"])
    print("Report:", REPORT_PATH.relative_to(ROOT))
    print("Source data modified: NO")
    print("Output data modified: NO")
    print("=" * 72)

    if not overall:
        raise SystemExit(2)

    print("C2.3D.11C.2: PASS")

if __name__ == "__main__":
    main()
