from pathlib import Path
from collections import Counter
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = ROOT / "data/itops_v1/processed/loghub_release_sanitized_v1"
MANIFEST_PATH = ROOT / "data/itops_v1/manifests/loghub_release_sanitization_v1.json"
D1_REPORT = ROOT / "reports/itops_v1/c23d11d1_jsonl_structure_audit.json"
REPORT_PATH = ROOT / "reports/itops_v1/c23d11d2_schema_comparison_audit.json"

DATASETS = ["Linux", "OpenSSH", "OpenStack", "Apache"]


def reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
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


def inspect_value(value, path, paths, types):

    paths.add(path)
    types.setdefault(path, Counter())[type_name(value)] += 1

    if isinstance(value, dict):
        for key, child in value.items():
            inspect_value(
                child, f"{path}.{key}", paths, types
            )

    elif isinstance(value, list):
        for child in value:
            inspect_value(
                child, f"{path}[*]", paths, types
            )


def audit_dataset(dataset, metadata):

    path = DATA_ROOT / f"{dataset}.jsonl"

    raw = path.read_bytes()
    actual_hash = sha256(raw)
    content = raw.decode("utf-8")

    presence = Counter()
    types = {}
    top_keys = Counter()
    schemas = Counter()

    errors = {
        "blank_lines": 0,
        "invalid_json": 0,
        "duplicate_keys": 0,
        "non_object_records": 0,
    }

    valid_records = 0

    for line_number, line in enumerate(content.splitlines(), 1):

        if not line.strip():
            errors["blank_lines"] += 1
            continue

        try:
            record = json.loads(
                line,
                object_pairs_hook=reject_duplicate_keys
            )

        except ValueError as exc:
            if "Duplicate JSON key" in str(exc):
                errors["duplicate_keys"] += 1
            else:
                errors["invalid_json"] += 1
            continue

        except json.JSONDecodeError:
            errors["invalid_json"] += 1
            continue

        if not isinstance(record, dict):
            errors["non_object_records"] += 1
            continue

        valid_records += 1

        schemas[tuple(sorted(record.keys()))] += 1

        for key in record:
            top_keys[key] += 1

        record_paths = set()

        inspect_value(
            record, "$", record_paths, types
        )

        for field in record_paths:
            presence[field] += 1

    expected_records = metadata.get("records")
    expected_hash = metadata.get("output_sha256")

    integrity = (
        valid_records == expected_records
        and actual_hash == expected_hash
        and all(value == 0 for value in errors.values())
    )

    field_schema = {}

    for field in sorted(types):
        field_schema[field] = {
            "present_records": presence[field],
            "presence_rate": round(
                presence[field] / valid_records, 6
            ) if valid_records else 0,
            "types": dict(types[field]),
        }

    result = {
        "records": valid_records,
        "expected_records": expected_records,
        "sha256": actual_hash,
        "hash_match": actual_hash == expected_hash,
        "integrity_status": "PASS" if integrity else "REVIEW_REQUIRED",
        "errors": errors,
        "top_level_fields": sorted(top_keys),
        "top_level_key_presence": dict(sorted(top_keys.items())),
        "schema_variants": len(schemas),
        "field_schema": field_schema,
    }

    print(f"\n[{dataset}]")
    print("Records:", valid_records)
    print("Top-level fields:", len(top_keys))
    print("Field paths:", len(field_schema))
    print("Schema variants:", len(schemas))
    print("Integrity:", result["integrity_status"])

    return result


def main():

    print("=" * 72)
    print("CALLTUNE C2.3D.11D.2 CROSS-DATASET SCHEMA AUDIT")
    print("=" * 72)

    d1 = json.loads(D1_REPORT.read_text(encoding="utf-8"))

    if d1.get("status") != "PASS":
        raise RuntimeError("D.1 report has not passed")

    manifest = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8"),
        object_pairs_hook=reject_duplicate_keys
    )

    results = {}

    for dataset in DATASETS:
        metadata = manifest["datasets"].get(dataset)

        if not isinstance(metadata, dict):
            raise RuntimeError(f"Missing manifest: {dataset}")

        results[dataset] = audit_dataset(dataset, metadata)

    # Compare top-level fields across datasets.
    top_sets = {
        dataset: set(results[dataset]["top_level_fields"])
        for dataset in DATASETS
    }

    common_top = set.intersection(*top_sets.values())
    union_top = set.union(*top_sets.values())

    # Compare all nested field paths.
    all_fields = set()

    for result in results.values():
        all_fields.update(result["field_schema"])

    field_comparison = {}
    type_variations = []

    for field in sorted(all_fields):

        per_dataset = {}
        type_union = set()
        present_datasets = []

        for dataset in DATASETS:

            schema = results[dataset]["field_schema"].get(field)

            if schema is None:
                per_dataset[dataset] = {
                    "present": False
                }
                continue

            present_datasets.append(dataset)

            field_types = set(schema["types"])
            type_union.update(field_types - {"null"})

            per_dataset[dataset] = {
                "present": True,
                "present_records": schema["present_records"],
                "presence_rate": schema["presence_rate"],
                "types": schema["types"],
            }

        variation = len(type_union) > 1

        item = {
            "datasets_present": present_datasets,
            "dataset_coverage": len(present_datasets),
            "non_null_type_union": sorted(type_union),
            "type_variation": variation,
            "per_dataset": per_dataset,
        }

        field_comparison[field] = item

        if variation:
            type_variations.append(field)

    common_fields = [
        field for field in sorted(all_fields)
        if len(field_comparison[field]["datasets_present"]) == 4
    ]

    partial_fields = [
        field for field in sorted(all_fields)
        if 1 < len(field_comparison[field]["datasets_present"]) < 4
    ]

    dataset_specific_fields = {
        dataset: [
            field for field in sorted(all_fields)
            if field_comparison[field]["datasets_present"] == [dataset]
        ]
        for dataset in DATASETS
    }

    integrity_pass = all(
        result["integrity_status"] == "PASS"
        for result in results.values()
    )

    report = {
        "audit": "C2.3D.11D.2",
        "status": "PASS" if integrity_pass else "REVIEW_REQUIRED",
        "schema_variation_status": (
            "REVIEW_REQUIRED"
            if type_variations
            else "NO_TYPE_CONFLICT_DETECTED"
        ),
        "datasets": results,
        "cross_dataset_comparison": {
            "dataset_count": len(DATASETS),
            "top_level_common_fields": sorted(common_top),
            "top_level_union_fields": sorted(union_top),
            "top_level_field_counts": {
                dataset: len(top_sets[dataset])
                for dataset in DATASETS
            },
            "nested_field_path_count": len(all_fields),
            "common_nested_fields": common_fields,
            "partial_shared_fields": partial_fields,
            "dataset_specific_fields": dataset_specific_fields,
            "type_variation_fields": type_variations,
            "field_comparison": field_comparison,
        },
        "summary": {
            "datasets": len(DATASETS),
            "total_records": sum(
                item["records"] for item in results.values()
            ),
            "common_nested_fields": len(common_fields),
            "partial_shared_fields": len(partial_fields),
            "type_variation_fields": len(type_variations),
            "integrity_pass": integrity_pass,
        },
        "source_data_modified": False,
        "output_data_modified": False,
        "model_inference": False,
        "network_operations": False,
        "git_staging": False,
        "git_commits": False,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 72)
    print("CROSS-DATASET COMPARISON SUMMARY")
    print("=" * 72)

    print(json.dumps(
        report["summary"],
        ensure_ascii=False,
        indent=2
    ))

    print("\nTop-level common fields:", len(common_top))
    print("Top-level union fields:", len(union_top))
    print("Nested common fields:", len(common_fields))
    print("Partial shared fields:", len(partial_fields))

    print("\nTYPE VARIATIONS:")

    for field in type_variations[:40]:
        print(field, field_comparison[field]["non_null_type_union"])

    print("\nSTATUS:", report["status"])
    print("SCHEMA VARIATIONS:", report["schema_variation_status"])
    print("REPORT:", REPORT_PATH)

    print("\nNo source data modified.")
    print("No output data modified.")
    print("No model inference.")
    print("No network operations.")
    print("No Git staging or commits.")

    return 0 if integrity_pass else 1


if __name__ == "__main__":
    sys.exit(main())
