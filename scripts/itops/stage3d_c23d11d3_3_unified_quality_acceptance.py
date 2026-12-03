
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/itops_v1/processed/loghub_release_sanitized_v1"
REPORTS = ROOT / "reports/itops_v1"
DOCS = ROOT / "docs/itops"

DATASETS = ["Linux", "OpenSSH", "OpenStack", "Apache"]
EXPECTED = 2000

FILES = {
    "safety": "c23d11b_release_safety_scan.json",
    "linkage": "c23d11c1_hash_linkage_audit.json",
    "delta": "c23d11c2_field_delta_audit.json",
    "replay": "c23d11c3_exact_replay_audit.json",
    "structure": "c23d11d1_jsonl_structure_audit.json",
    "schema": "c23d11d2_schema_comparison_audit.json",
    "completeness": "c23d11d3_completeness_profile_audit.json",
    "http": "c23d11d3_2_3_openstack_http_coverage_audit.json",
}

OUT = REPORTS / "c23d11d3_3_unified_quality_acceptance.json"
DICT = DOCS / "ITOPS_RELEASE_DATA_DICTIONARY.md"
QUALITY = DOCS / "ITOPS_RELEASE_DATA_QUALITY.md"
EMBEDDED = DATA / "sanitization_manifest.json"
EXTERNAL = ROOT / "data/itops_v1/manifests/loghub_release_sanitization_v1.json"


class DuplicateKeyError(ValueError):
    pass


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise DuplicateKeyError(key)
        obj[key] = value
    return obj


def load(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def all_true(obj):
    return isinstance(obj, dict) and all(v is True for v in obj.values())


def all_zero(obj):
    if obj is None:
        return True
    if isinstance(obj, bool):
        return True
    if isinstance(obj, (int, float)):
        return obj == 0
    if isinstance(obj, list):
        return not obj or all(all_zero(x) for x in obj)
    if isinstance(obj, dict):
        return all(all_zero(x) for x in obj.values())
    return False


def main():
    print("=" * 72)
    print("CALLTUNE C2.3D.11D.3.3 UNIFIED QUALITY ACCEPTANCE")
    print("=" * 72)

    audits = {k: load(REPORTS / v) for k, v in FILES.items()}
    checks = {
        f"prior_{k}_audit_pass": v.get("status") == "PASS"
        for k, v in audits.items()
    }

    embedded, external = load(EMBEDDED), load(EXTERNAL)
    checks["embedded_external_manifest_equal"] = embedded == external

    safety = audits["safety"]
    checks["release_security_scan_pass"] = (
        safety.get("security_pass") is True
        and all_zero(safety.get("findings_by_category"))
        and all_zero(safety.get("metadata_findings"))
    )
    checks["release_structure_scan_pass"] = (
        safety.get("structure_pass") is True
    )
    checks["safety_manifest_equality"] = (
        safety.get("embedded_external_manifest_equal") is True
    )

    dictionary = defaultdict(dict)
    dataset_results = {}
    total_records = 0

    for ds in DATASETS:
        path = DATA / f"{ds}.jsonl"
        raw = path.read_bytes()
        actual_hash = digest(raw)
        records = blank = invalid = duplicates = non_objects = 0

        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    blank += 1
                    continue
                try:
                    obj = json.loads(
                        line,
                        object_pairs_hook=unique_object
                    )
                except DuplicateKeyError:
                    duplicates += 1
                    invalid += 1
                    continue
                except Exception:
                    invalid += 1
                    continue

                if not isinstance(obj, dict):
                    non_objects += 1
                else:
                    records += 1

        total_records += records

        m = embedded["datasets"][ds]
        link = audits["linkage"]["datasets"][ds]
        delta = audits["delta"]["datasets"][ds]
        replay = audits["replay"]["datasets"][ds]
        structure = audits["structure"]["datasets"][ds]
        schema = audits["schema"]["datasets"][ds]
        complete = audits["completeness"]["datasets"][ds]

        ds_checks = {
            "record_count_2000": records == EXPECTED,

            "manifest_hash_count": (
                m.get("records") == records
                and m.get("output_sha256") == actual_hash
            ),

            "hash_linkage": (
                all_true(link.get("checks"))
                and link.get("actual_output_sha256") == actual_hash
                and link.get("output_count") == records
            ),

            "field_delta": (
                delta.get("status") == "PASS"
                and all_true(delta.get("checks"))
            ),

            "exact_replay": (
                replay.get("status") == "PASS"
                and all_true(replay.get("checks"))
                and replay.get("exact_replay_matches") == EXPECTED
                and replay.get("mismatch_record_count") == 0
            ),

            "jsonl_structure": (
                structure.get("hash_match") is True
                and structure.get("record_count_match") is True
                and structure.get("valid_records") == records
                and not any((blank, invalid, duplicates, non_objects))
            ),

            "schema_integrity": (
                schema.get("integrity_status") == "PASS"
                and schema.get("hash_match") is True
            ),

            "completeness_integrity": (
                complete.get("integrity_status") == "PASS"
                and complete.get("hash_match") is True
                and complete.get("records") == records
            ),
        }

        for field, metric in complete.get("fields", {}).items():
            if not isinstance(metric, dict):
                continue

            states = metric.get("value_states_by_record", {})

            dictionary[field][ds] = {
                "present": metric.get("present_records", 0),
                "missing": metric.get("missing_records", 0),
                "types": metric.get("type_counts_by_occurrence", {}),
                "states": states if isinstance(states, dict) else {},
            }

        dataset_results[ds] = {
            "records": records,
            "bytes": len(raw),
            "sha256": actual_hash,
            "blank_lines": blank,
            "invalid_json": invalid,
            "duplicate_key_records": duplicates,
            "non_object_records": non_objects,
            "sanitization": {
                "modified_records": m.get("modified_records", 0),
                "replacement_counts": m.get("replacement_counts", {}),
                "input_sha256": m.get("input_sha256"),
                "output_sha256": m.get("output_sha256"),
            },
            "checks": ds_checks,
            "status": (
                "PASS" if all(ds_checks.values())
                else "REVIEW_REQUIRED"
            ),
        }

        for name, ok in ds_checks.items():
            print(
                "[PASS]" if ok else "[REVIEW]",
                ds, name, ok
            )

    paths = sorted(dictionary)

    common = [
        p for p in paths if len(dictionary[p]) == 4
    ]
    partial = [
        p for p in paths if len(dictionary[p]) in (2, 3)
    ]
    specific = [
        p for p in paths if len(dictionary[p]) == 1
    ]

    coverage = {
        str(n): sum(
            len(dictionary[p]) == n for p in paths
        )
        for n in (1, 2, 3, 4)
    }

    http = audits["http"]
    hs = http.get("summary", {})

    checks["openstack_http_coverage"] = (
        http.get("status") == "PASS"
        and http.get("input_sha256")
            == dataset_results["OpenStack"]["sha256"]
        and hs.get("total_records") == 2000
        and hs.get("http_records") == 1017
        and hs.get("non_http_records") == 983
        and hs.get("partial_http_records") == 0
        and hs.get("unexpected_http_fields") == 0
        and all_true(http.get("checks"))
    )

    checks["all_datasets_total_8000"] = (
        total_records == 8000
        and all(
            x["records"] == EXPECTED
            for x in dataset_results.values()
        )
    )

    checks["schema_type_variations_zero"] = (
        audits["schema"].get("summary", {})
        .get("type_variation_fields") == 0
    )

    checks["field_coverage_matches_prior_review"] = (
        len(paths) == 56
        and coverage == {
            "1": 15,
            "2": 1,
            "3": 3,
            "4": 37
        }
    )

    sanitization = {
        "modified_records": sum(
            embedded["datasets"][d].get(
                "modified_records", 0
            )
            for d in DATASETS
        ),
        "ipv4_replacements": sum(
            embedded["datasets"][d]
            .get("replacement_counts", {})
            .get("ipv4", 0)
            for d in DATASETS
        ),
        "email_replacements": sum(
            embedded["datasets"][d]
            .get("replacement_counts", {})
            .get("email", 0)
            for d in DATASETS
        ),
    }

    summary = audits["completeness"].get("summary", {})

    report = {
        "audit": "C2.3D.11D.3.3",
        "status": (
            "PASS" if all(checks.values())
            else "REVIEW_REQUIRED"
        ),
        "summary": {
            "datasets": 4,
            "total_records": total_records,
            "unique_field_paths": len(paths),
            "coverage_distribution": coverage,
            "common_fields_4_of_4": len(common),
            "partially_shared_fields_2_or_3": len(partial),
            "dataset_specific_fields_1_of_4": len(specific),
            "field_path_counts": summary.get(
                "field_path_counts", {}
            ),
            "fields_with_missing_records": summary.get(
                "fields_with_missing_records", {}
            ),
            "fields_with_empty_or_null_values": summary.get(
                "fields_with_empty_or_null_values", {}
            ),
            "sanitization": sanitization,
            "openstack_http": hs,
        },
        "datasets": dataset_results,
        "field_dictionary": dict(dictionary),
        "field_coverage": {
            "common": common,
            "partial": partial,
            "dataset_specific": specific,
        },
        "security_findings_by_category": safety.get(
            "findings_by_category", {}
        ),
        "checks": checks,
        "limitations": [
            "Missing fields, JSON null, empty strings, empty objects and empty arrays are distinct states.",
            "No values were imputed and no labels or root causes were invented.",
            "This acceptance does not establish label correctness or model performance.",
            "OpenStack HTTP classification follows the audited http_method-presence rule.",
        ],
        "source_data_modified": False,
        "release_data_modified": False,
        "model_inference": False,
        "network_operations": False,
        "git_staging": False,
        "git_commit": False,
    }

    REPORTS.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)

    OUT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8"
    )

    # Structural data dictionary.
    rows = [
        "# CallTune ITOPS Release Data Dictionary",
        "",
        f"- Status: **{report['status']}**",
        f"- Records: **{total_records}**",
        f"- Unique field paths: **{len(paths)}**",
        "",
        "Missing, null, empty string, empty object and empty array are distinct states.",
        "",
        "| Field path | Layer | Coverage | Types | Presence by dataset | Null / empty states |",
        "|---|---|---:|---|---|---|",
    ]

    for p in paths:
        per = dictionary[p]

        types = sorted({
            str(t)
            for x in per.values()
            for t in x["types"]
        })

        presence = []
        empty_states = []

        for ds in DATASETS:
            x = per.get(ds)

            if x is None:
                presence.append(f"{ds}: absent")
                continue

            presence.append(
                f"{ds}: {x['present']}/2000"
            )

            notable = {
                k: v
                for k, v in x["states"].items()
                if isinstance(v, int)
                and v > 0
                and (k == "null" or k.startswith("empty_"))
            }

            if notable:
                empty_states.append(
                    ds + ": "
                    + ", ".join(
                        f"{k}={v}"
                        for k, v in sorted(notable.items())
                    )
                )

        layer = (
            "record root" if p == "$"
            else "source_fields"
            if p.startswith("$.source_fields.")
            else "attributes"
            if p.startswith("$.attributes.")
            else "normalized top-level"
        )

        rows.append(
            f"| `{p}` | {layer} | {len(per)}/4 | "
            f"{', '.join(types)} | "
            f"{'; '.join(presence)} | "
            f"{'; '.join(empty_states) or 'none reported'} |"
        )

    rows += [
        "",
        "## Coverage",
        "",
        f"- Shared by all four datasets: {len(common)}",
        f"- Shared by two or three datasets: {len(partial)}",
        f"- Dataset-specific: {len(specific)}",
        "",
    ]

    DICT.write_text(
        "\n".join(rows),
        encoding="utf-8"
    )

    # Human-readable acceptance report.
    quality = [
        "# CallTune ITOPS Release Data Quality Acceptance",
        "",
        f"**Status: {report['status']}**",
        "",
        f"- Datasets: 4; total records: {total_records}; expected: 2,000 per dataset.",
        "",
        "## Dataset integrity",
        "",
        "| Dataset | Records | Field paths | Missing-field paths | Null/empty fields | SHA256 |",
        "|---|---:|---:|---:|---:|---|",
    ]

    missing = summary.get(
        "fields_with_missing_records", {}
    )
    empty = summary.get(
        "fields_with_empty_or_null_values", {}
    )
    counts = summary.get("field_path_counts", {})

    for ds in DATASETS:
        x = dataset_results[ds]

        quality.append(
            f"| {ds} | {x['records']} | "
            f"{counts.get(ds, 'n/a')} | "
            f"{missing.get(ds, 'n/a')} | "
            f"{empty.get(ds, 'n/a')} | "
            f"`{x['sha256']}` |"
        )

    quality += [
        "",
        "## Sanitization",
        "",
        f"- Modified records: {sanitization['modified_records']}",
        f"- IPv4 replacements: {sanitization['ipv4_replacements']}",
        f"- Email replacements: {sanitization['email_replacements']}",
        "",
        "## Schema",
        "",
        f"- Unique field paths: {len(paths)}",
        f"- Shared / partial / dataset-specific: {len(common)} / {len(partial)} / {len(specific)}",
        f"- Type variation fields: {audits['schema'].get('summary', {}).get('type_variation_fields', 'n/a')}",
        "",
        "## OpenStack HTTP",
        "",
        f"- HTTP: {hs.get('http_records', 'n/a')}; non-HTTP: {hs.get('non_http_records', 'n/a')}",
        f"- Partial HTTP: {hs.get('partial_http_records', 'n/a')}",
        f"- Unexpected HTTP fields: {hs.get('unexpected_http_fields', 'n/a')}",
        "",
        "## Acceptance checks",
        "",
    ]

    quality += [
        f"- [{'x' if ok else ' '}] `{name}`"
        for name, ok in checks.items()
    ]

    quality += [
        "",
        "## Limitations",
        "",
        "- This validates release structure, schema, completeness evidence, sanitization and hash lineage.",
        "- It does not establish anomaly-label correctness, root-cause correctness or model performance.",
        "- No missing values were imputed; no labels or root causes were invented.",
        "",
        "## Change boundary",
        "",
        "- Source and release data modified: NO",
        "- Model inference / network operations: NO",
        "- Git staging / commits: NO",
        "",
    ]

    QUALITY.write_text(
        "\n".join(quality),
        encoding="utf-8"
    )

    failed = [
        k for k, v in checks.items() if not v
    ]

    print("\n" + "=" * 72)
    print("Records:", total_records, "| Field paths:", len(paths))
    print("Coverage 1/2/3/4 datasets:", coverage)
    print("Failed checks:", failed or "NONE")
    print("STATUS:", report["status"])
    print("JSON:", OUT)
    print("DICTIONARY:", DICT)
    print("QUALITY:", QUALITY)
    print("Source/release data modified: NO")
    print("Model inference/network/Git operations: NO")
    print("=" * 72)

    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print("[FATAL]", repr(exc))
        sys.exit(2)
