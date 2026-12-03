from pathlib import Path
from collections import Counter
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = ROOT / "data/itops_v1/processed/loghub_release_sanitized_v1"
MANIFEST_PATH = ROOT / "data/itops_v1/manifests/loghub_release_sanitization_v1.json"

D1_REPORT = ROOT / "reports/itops_v1/c23d11d1_jsonl_structure_audit.json"
D2_REPORT = ROOT / "reports/itops_v1/c23d11d2_schema_comparison_audit.json"

REPORT_PATH = ROOT / "reports/itops_v1/c23d11d3_completeness_profile_audit.json"

DATASETS = ["Linux", "OpenSSH", "OpenStack", "Apache"]


class DuplicateKeyError(ValueError):
    pass


def reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateKeyError(key)
        result[key] = value
    return result


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def type_name(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    if isinstance(value, str):
        return "string"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    return type(value).__name__


def value_state(value):

    if value is None:
        return "null"

    if isinstance(value, str):
        if value == "":
            return "empty_string"
        if not value.strip():
            return "whitespace_string"
        return "nonempty_string"

    if isinstance(value, dict):
        return "empty_object" if not value else "nonempty_object"

    if isinstance(value, list):
        return "empty_array" if not value else "nonempty_array"

    return "nonempty_scalar"


def inspect_value(
    value,
    path,
    type_counts,
    occurrence_states,
    record_states
):

    type_counts.setdefault(path, Counter())[type_name(value)] += 1

    state = value_state(value)

    occurrence_states.setdefault(path, Counter())[state] += 1

    record_states.setdefault(path, set()).add(state)

    if isinstance(value, dict):

        for key, child in value.items():
            inspect_value(
                child,
                f"{path}.{key}",
                type_counts,
                occurrence_states,
                record_states
            )

    elif isinstance(value, list):

        for child in value:
            inspect_value(
                child,
                f"{path}[*]",
                type_counts,
                occurrence_states,
                record_states
            )


def audit_dataset(dataset, metadata):

    path = DATA_ROOT / f"{dataset}.jsonl"

    raw = path.read_bytes()
    actual_hash = sha256(raw)

    content = raw.decode("utf-8")

    field_presence = Counter()
    type_counts = {}
    occurrence_states = {}
    record_state_counts = {}

    top_level_presence = Counter()

    errors = {
        "blank_lines": 0,
        "invalid_json": 0,
        "duplicate_keys": 0,
        "non_object_records": 0,
    }

    valid_records = 0
    total_lines = 0

    for line_number, line in enumerate(content.splitlines(), 1):

        total_lines += 1

        if not line.strip():
            errors["blank_lines"] += 1
            continue

        try:
            record = json.loads(
                line,
                object_pairs_hook=reject_duplicate_keys
            )

        except DuplicateKeyError:
            errors["duplicate_keys"] += 1
            continue

        except json.JSONDecodeError:
            errors["invalid_json"] += 1
            continue

        if not isinstance(record, dict):
            errors["non_object_records"] += 1
            continue

        valid_records += 1

        for key in record:
            top_level_presence[key] += 1

        record_states = {}

        inspect_value(
            record,
            "$",
            type_counts,
            occurrence_states,
            record_states
        )

        for field, states in record_states.items():

            field_presence[field] += 1

            if len(states) == 1:
                state = next(iter(states))
            else:
                state = "mixed"

            record_state_counts.setdefault(
                field, Counter()
            )[state] += 1

    expected_records = metadata.get("records")
    expected_hash = metadata.get("output_sha256")

    integrity_pass = (
        valid_records == expected_records
        and actual_hash == expected_hash
        and all(value == 0 for value in errors.values())
    )

    fields = {}

    for field in sorted(type_counts):

        present = field_presence[field]
        missing = valid_records - present

        states = dict(record_state_counts[field])

        empty_states = [
            "null",
            "empty_string",
            "whitespace_string",
            "empty_array",
            "empty_object"
        ]

        empty_records = sum(
            states.get(state, 0)
            for state in empty_states
        )

        fields[field] = {
            "present_records": present,
            "missing_records": missing,
            "presence_rate": round(
                present / valid_records, 6
            ) if valid_records else 0,
            "type_counts_by_occurrence": dict(
                type_counts[field]
            ),
            "value_states_by_record": states,
            "empty_or_null_records": empty_records,
            "occurrence_states": dict(
                occurrence_states[field]
            )
        }

    result = {
        "records": valid_records,
        "expected_records": expected_records,
        "total_lines": total_lines,
        "sha256": actual_hash,
        "hash_match": actual_hash == expected_hash,
        "integrity_status": (
            "PASS" if integrity_pass else "REVIEW_REQUIRED"
        ),
        "errors": errors,
        "top_level_field_presence": dict(
            sorted(top_level_presence.items())
        ),
        "field_path_count": len(fields),
        "fields": fields,
    }

    print("\n" + "-" * 68)
    print("DATASET:", dataset)
    print("-" * 68)

    print("Records:", valid_records)
    print("Field paths:", len(fields))
    print("Integrity:", result["integrity_status"])

    missing_fields = [
        name for name, item in fields.items()
        if item["missing_records"] > 0
    ]

    incomplete_fields = [
        name for name, item in fields.items()
        if item["empty_or_null_records"] > 0
    ]

    print("Fields with missing records:", len(missing_fields))
    print("Fields with empty/null values:", len(incomplete_fields))

    print("\n[FIELD QUALITY EXCEPTIONS]")

    for name, item in fields.items():

        if (
            item["missing_records"] > 0
            or item["empty_or_null_records"] > 0
        ):
            print(
                name,
                {
                    "present": item["present_records"],
                    "missing": item["missing_records"],
                    "states": item["value_states_by_record"]
                }
            )

    print("\n[STRUCTURAL ERRORS]")
    print(errors)

    return result


def main():

    print("=" * 72)
    print("CALLTUNE C2.3D.11D.3.1 COMPLETENESS PROFILE AUDIT")
    print("=" * 72)

    for previous_path in [D1_REPORT, D2_REPORT]:

        if not previous_path.is_file():
            raise RuntimeError(
                f"Previous audit report missing: {previous_path}"
            )

        previous = json.loads(
            previous_path.read_text(encoding="utf-8")
        )

        if previous.get("status") != "PASS":
            raise RuntimeError(
                f"Previous audit not passed: {previous_path.name}"
            )

        print("[PASS] Previous audit:", previous_path.name)

    manifest = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8"),
        object_pairs_hook=reject_duplicate_keys
    )

    results = {}

    for dataset in DATASETS:

        metadata = manifest["datasets"].get(dataset)

        if not isinstance(metadata, dict):
            raise RuntimeError(
                f"Missing manifest metadata: {dataset}"
            )

        results[dataset] = audit_dataset(
            dataset, metadata
        )

    integrity_pass = all(
        item["integrity_status"] == "PASS"
        for item in results.values()
    )

    summary = {
        "datasets": len(DATASETS),
        "total_records": sum(
            item["records"] for item in results.values()
        ),
        "integrity_pass": integrity_pass,
        "field_path_counts": {
            dataset: item["field_path_count"]
            for dataset, item in results.items()
        },
        "fields_with_missing_records": {
            dataset: sum(
                field["missing_records"] > 0
                for field in item["fields"].values()
            )
            for dataset, item in results.items()
        },
        "fields_with_empty_or_null_values": {
            dataset: sum(
                field["empty_or_null_records"] > 0
                for field in item["fields"].values()
            )
            for dataset, item in results.items()
        }
    }

    report = {
        "audit": "C2.3D.11D.3.1",
        "status": (
            "PASS" if integrity_pass else "REVIEW_REQUIRED"
        ),
        "interpretation": (
            "Descriptive completeness profile. "
            "Missing or empty values are not automatically "
            "classified as data defects."
        ),
        "datasets": results,
        "summary": summary,
        "source_data_modified": False,
        "output_data_modified": False,
        "model_inference": False,
        "network_operations": False,
        "git_staging": False,
        "git_commits": False
    }

    REPORT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 72)
    print("COMPLETENESS AUDIT SUMMARY")
    print("=" * 72)

    print(json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    ))

    print("\nSTATUS:", report["status"])
    print("REPORT:", REPORT_PATH)

    print("\nNo source data modified.")
    print("No processed data modified.")
    print("No model inference.")
    print("No network operations.")
    print("No Git staging or commits.")

    return 0 if integrity_pass else 1


if __name__ == "__main__":
    sys.exit(main())
