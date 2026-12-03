from pathlib import Path
from collections import defaultdict
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data/itops_v1/processed/loghub_release_sanitized_v1/OpenStack.jsonl"

REPORT = ROOT / "reports/itops_v1/c23d11d3_2_3_openstack_http_coverage_audit.json"

REQUIRED = [
    "client_ip",
    "http_method",
    "http_status",
    "http_version",
    "latency_seconds",
    "request_path",
    "response_bytes",
]

def main():
    if not DATA.is_file():
        raise FileNotFoundError(DATA)

    stats = defaultdict(lambda: {
        "total": 0,
        "http": 0,
        "non_http": 0,
        "partial": 0,
    })

    total = 0
    http_total = 0
    non_http_total = 0
    partial_total = 0
    unexpected_total = 0

    with DATA.open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            total += 1

            attrs = record.get("attributes") or {}
            source = record.get("source_fields") or {}

            component = (
                record.get("component")
                or source.get("Component")
                or "<NULL>"
            )

            has_method = attrs.get("http_method") not in (
                None, ""
            )

            present = [
                key for key in REQUIRED
                if attrs.get(key) is not None
            ]

            item = stats[component]
            item["total"] += 1

            if has_method:
                http_total += 1
                item["http"] += 1

                missing = [
                    key for key in REQUIRED
                    if attrs.get(key) is None
                ]

                if missing:
                    partial_total += 1
                    item["partial"] += 1

            else:
                non_http_total += 1
                item["non_http"] += 1

                if present:
                    unexpected_total += 1

    component_alignment = all(
        item["http"] in (0, item["total"])
        for item in stats.values()
    )

    checks = {
        "record_count": total == 2000,
        "http_count": http_total == 1017,
        "non_http_count": non_http_total == 983,
        "no_partial_http": partial_total == 0,
        "no_unexpected_http_fields": unexpected_total == 0,
        "component_alignment": component_alignment,
    }

    raw_hash = hashlib.sha256(DATA.read_bytes()).hexdigest()

    result = {
        "audit": "C2.3D.11D.3.2.3",
        "dataset": "OpenStack",
        "input": str(DATA.relative_to(ROOT)),
        "input_sha256": raw_hash,
        "classification_rule": (
            "http_method presence identifies HTTP records"
        ),
        "required_http_fields": REQUIRED,
        "summary": {
            "total_records": total,
            "http_records": http_total,
            "non_http_records": non_http_total,
            "partial_http_records": partial_total,
            "unexpected_http_fields": unexpected_total,
        },
        "components": dict(sorted(stats.items())),
        "checks": checks,
        "status": (
            "PASS" if all(checks.values())
            else "REVIEW_REQUIRED"
        ),
        "source_data_modified": False,
        "model_inference": False,
        "network_operations": False,
    }

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("=" * 72)
    print("C2.3D.11D.3.2.3 RELEASE AUDIT")
    print("=" * 72)

    for name, passed in checks.items():
        print(
            "[PASS]" if passed else "[REVIEW]",
            name,
            passed
        )

    print("\nStatus:", result["status"])
    print("Report:", REPORT)

    if result["status"] != "PASS":
        return 1

    print("\nAUDIT EVIDENCE: PASS")
    print("Dataset files modified: NO")
    print("Model inference: NO")
    print("Network operations: NO")

    return 0

if __name__ == "__main__":
    sys.exit(main())
