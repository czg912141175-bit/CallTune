from pathlib import Path
from collections import Counter
import hashlib
import json
import sys


ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = (
    ROOT
    / "data/itops_v1/processed/"
    / "loghub_release_sanitized_v1"
)

MANIFEST_PATH = (
    ROOT
    / "data/itops_v1/manifests/"
    / "loghub_release_sanitization_v1.json"
)

REPORT_PATH = (
    ROOT
    / "reports/itops_v1/"
    / "c23d11d1_jsonl_structure_audit.json"
)

DATASETS = ["Linux", "OpenSSH", "OpenStack", "Apache"]


class DuplicateJSONKeyError(ValueError):
    pass


def reject_duplicate_keys(pairs):
    result = {}

    for key, value in pairs:
        if key in result:
            raise DuplicateJSONKeyError(key)
        result[key] = value

    return result


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def json_type(value):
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


def inspect_value(value, path, record_paths, stats):

    record_paths.add(path)

    item = stats.setdefault(
        path,
        {
            "present_records": 0,
            "types": Counter(),
            "null_occurrences": 0,
            "empty_string_occurrences": 0,
            "array_lengths": [],
        }
    )

    item["types"][json_type(value)] += 1

    if value is None:
        item["null_occurrences"] += 1

    if isinstance(value, str) and value == "":
        item["empty_string_occurrences"] += 1

    if isinstance(value, dict):

        for key, child in value.items():
            inspect_value(
                child,
                f"{path}.{key}",
                record_paths,
                stats
            )

    elif isinstance(value, list):

        item["array_lengths"].append(len(value))

        for child in value:
            inspect_value(
                child,
                f"{path}[*]",
                record_paths,
                stats
            )


def audit_dataset(dataset, manifest_meta):

    path = DATA_ROOT / f"{dataset}.jsonl"

    if not path.is_file():
        raise FileNotFoundError(str(path))

    raw = path.read_bytes()
    actual_hash = sha256(raw)

    print("\n" + "=" * 68)
    print("DATASET:", dataset)
    print("=" * 68)

    result = {
        "file": str(path.relative_to(ROOT)),
        "bytes": len(raw),
        "sha256": actual_hash,
        "utf8_valid": True,
        "physical_lines": 0,
        "blank_lines": 0,
        "invalid_json_lines": 0,
        "duplicate_key_records": 0,
        "non_object_records": 0,
        "valid_records": 0,
        "parse_error_examples": [],
    }

    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        result["utf8_valid"] = False
        result["encoding_error"] = {
            "start": exc.start,
            "reason": exc.reason,
        }
        result["status"] = "REVIEW_REQUIRED"
        return result

    lines = content.splitlines()
    result["physical_lines"] = len(lines)

    field_stats = {}
    top_level_keys = Counter()
    schema_variants = Counter()

    for line_number, line in enumerate(lines, 1):

        if not line.strip():
            result["blank_lines"] += 1
            continue

        try:
            record = json.loads(
                line,
                object_pairs_hook=reject_duplicate_keys
            )

        except DuplicateJSONKeyError:
            result["duplicate_key_records"] += 1

            if len(result["parse_error_examples"]) < 20:
                result["parse_error_examples"].append({
                    "line": line_number,
                    "type": "duplicate_json_key",
                })
            continue

        except json.JSONDecodeError as exc:
            result["invalid_json_lines"] += 1

            if len(result["parse_error_examples"]) < 20:
                result["parse_error_examples"].append({
                    "line": line_number,
                    "type": "invalid_json",
                    "reason": exc.msg,
                })
            continue

        if not isinstance(record, dict):
            result["non_object_records"] += 1
            continue

        result["valid_records"] += 1

        keys = tuple(sorted(record.keys()))

        schema_variants[keys] += 1

        for key in record:
            top_level_keys[key] += 1

        record_paths = set()

        inspect_value(
            record,
            "$",
            record_paths,
            field_stats
        )

        for field_path in record_paths:
            field_stats[field_path]["present_records"] += 1

    expected_records = manifest_meta.get("records")
    expected_hash = manifest_meta.get("output_sha256")

    result["expected_records"] = expected_records
    result["expected_sha256"] = expected_hash

    result["record_count_match"] = (
        result["valid_records"] == expected_records
        if expected_records is not None
        else False
    )

    result["hash_match"] = (
        actual_hash == expected_hash
        if expected_hash
        else False
    )

    result["top_level_key_presence"] = dict(
        sorted(top_level_keys.items())
    )

    result["top_level_schema_variants"] = [
        {
            "keys": list(keys),
            "records": count,
        }
        for keys, count in sorted(
            schema_variants.items(),
            key=lambda item: (-item[1], item[0])
        )
    ]

    result["field_schema"] = {}

    for field_path, item in sorted(field_stats.items()):

        lengths = item["array_lengths"]

        result["field_schema"][field_path] = {
            "present_records": item["present_records"],
            "types": dict(item["types"]),
            "null_occurrences": item["null_occurrences"],
            "empty_string_occurrences": (
                item["empty_string_occurrences"]
            ),
            "array_length": {
                "min": min(lengths) if lengths else None,
                "max": max(lengths) if lengths else None,
                "empty_arrays": (
                    sum(length == 0 for length in lengths)
                    if lengths else 0
                ),
            },
        }

    checks = [
        result["utf8_valid"],
        result["blank_lines"] == 0,
        result["invalid_json_lines"] == 0,
        result["duplicate_key_records"] == 0,
        result["non_object_records"] == 0,
        result["record_count_match"],
        result["hash_match"],
    ]

    result["status"] = (
        "PASS" if all(checks)
        else "REVIEW_REQUIRED"
    )

    print("Physical lines:", result["physical_lines"])
    print("Valid records:", result["valid_records"])
    print("Blank lines:", result["blank_lines"])
    print("Invalid JSON:", result["invalid_json_lines"])
    print("Duplicate keys:", result["duplicate_key_records"])
    print("Non-object records:", result["non_object_records"])
    print("Top-level fields:", len(top_level_keys))
    print("Schema variants:", len(schema_variants))
    print("Field paths:", len(field_stats))
    print("Manifest record match:", result["record_count_match"])
    print("SHA256 match:", result["hash_match"])
    print("STATUS:", result["status"])

    return result


def main():

    print("=" * 68)
    print("CALLTUNE C2.3D.11D.1 JSONL STRUCTURE AUDIT")
    print("=" * 68)

    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(str(MANIFEST_PATH))

    manifest = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8"),
        object_pairs_hook=reject_duplicate_keys
    )

    manifest_datasets = manifest.get("datasets", {})

    if not isinstance(manifest_datasets, dict):
        raise RuntimeError("Invalid manifest datasets structure")

    results = {}

    for dataset in DATASETS:

        metadata = manifest_datasets.get(dataset)

        if not isinstance(metadata, dict):
            raise RuntimeError(
                f"Missing manifest metadata: {dataset}"
            )

        results[dataset] = audit_dataset(
            dataset,
            metadata
        )

    overall_pass = all(
        item["status"] == "PASS"
        for item in results.values()
    )

    report = {
        "audit": "C2.3D.11D.1",
        "status": "PASS" if overall_pass else "REVIEW_REQUIRED",
        "datasets": results,
        "summary": {
            "datasets_scanned": len(results),
            "total_records": sum(
                item.get("valid_records", 0)
                for item in results.values()
            ),
            "total_field_paths": sum(
                len(item.get("field_schema", {}))
                for item in results.values()
            ),
        },
        "source_data_modified": False,
        "output_data_modified": False,
        "model_inference": False,
        "network_operations": False,
        "git_staging": False,
        "git_commits": False,
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 68)
    print("C2.3D.11D.1 SUMMARY")
    print("=" * 68)
    print(json.dumps(
        report["summary"],
        ensure_ascii=False,
        indent=2
    ))
    print("STATUS:", report["status"])
    print("REPORT:", REPORT_PATH)

    print("Source data modified: NO")
    print("Output data modified: NO")
    print("Model inference: NO")
    print("Network operations: NO")
    print("Git staging: NO")
    print("Git commits: NO")

    print("=" * 68)

    return 0 if overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())
