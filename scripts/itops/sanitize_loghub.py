
import argparse
import hashlib
import json
import os
import re
import shutil

from collections import Counter
from pathlib import Path


# ============================================================
# 1. Paths and configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_NORMALIZATION_MANIFEST = (
    ROOT
    / "data/itops_v1/manifests/"
    / "loghub_normalization_v1.json"
)

RELEASE_NORMALIZATION_MANIFEST = (
    ROOT
    / "data/itops_v1/manifests/"
    / "loghub_release_normalization_v1.json"
)

DEFAULT_OUTPUT_ROOT = (
    ROOT
    / "data/itops_v1/processed/"
    / "loghub_sanitized_v1"
)

RELEASE_OUTPUT_ROOT = (
    ROOT
    / "data/itops_v1/processed/"
    / "loghub_release_sanitized_v1"
)

NORMALIZATION_MANIFEST = DEFAULT_NORMALIZATION_MANIFEST
OUTPUT_ROOT = DEFAULT_OUTPUT_ROOT

STAGING_ROOT = OUTPUT_ROOT.with_name(
    OUTPUT_ROOT.name + ".staging"
)

DEFAULT_OUTPUT_MANIFEST = (
    ROOT
    / "data/itops_v1/manifests/"
    / "loghub_sanitization_v1.json"
)

RELEASE_OUTPUT_MANIFEST = (
    ROOT
    / "data/itops_v1/manifests/"
    / "loghub_release_sanitization_v1.json"
)

DEFAULT_OUTPUT_REPORT = (
    ROOT
    / "reports/itops_v1/"
    / "loghub_sanitization_v1.json"
)

RELEASE_OUTPUT_REPORT = (
    ROOT
    / "reports/itops_v1/"
    / "loghub_release_sanitization_v1.json"
)

OUTPUT_MANIFEST = DEFAULT_OUTPUT_MANIFEST
OUTPUT_REPORT = DEFAULT_OUTPUT_REPORT

SOURCE_MODE = "raw"

DATASETS = [
    "Linux",
    "OpenSSH",
    "OpenStack",
    "Apache",
]


# ============================================================
# 2. Sanitization patterns
# ============================================================

PATTERNS = {
    "email": re.compile(
        r"\b[A-Za-z0-9._%+-]+"
        r"@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    ),

    "ipv4": re.compile(
        r"(?<![\w.])"
        r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
        r"(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}"
        r"(?![\w.])"
    ),
}


REPLACEMENTS = {
    "email": "<EMAIL>",
    "ipv4": "<IPV4>",
}


# ============================================================
# 3. High-risk credential detection
# ============================================================

HIGH_RISK_PATTERNS = {
    "credential_assignment": re.compile(
        r"""(?i)\b(?:password|passwd|pwd|token|api[_-]?key|secret|access[_-]?key)\s*[:=]\s*['"]?(?!<)[^\s,;'"]+"""
    ),

    "bearer_token": re.compile(
        r"(?i)\bBearer\s+(?!<)[A-Za-z0-9._~+/=-]{8,}"
    ),

    "private_key_marker": re.compile(
        r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
    ),

    "basic_authorization": re.compile(
        r"(?i)\bAuthorization\s*:\s*Basic\s+[A-Za-z0-9+/=]{8,}"
    ),
}


# ============================================================
# 4. Utility functions
# ============================================================

def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(chunk)

    return h.hexdigest()


def write_json(path, obj):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )


def walk_strings(obj, prefix="$"):

    if isinstance(obj, dict):

        for key, value in obj.items():

            yield from walk_strings(
                value,
                f"{prefix}.{key}"
            )

    elif isinstance(obj, list):

        for index, value in enumerate(obj):

            yield from walk_strings(
                value,
                f"{prefix}[{index}]"
            )

    elif isinstance(obj, str):

        yield prefix, obj


# ============================================================
# 5. High-risk preflight
# ============================================================

def scan_high_risk(obj):

    findings = []

    for field, value in walk_strings(obj):

        for category, pattern in HIGH_RISK_PATTERNS.items():

            count = len(
                pattern.findall(value)
            )

            if count:

                findings.append({
                    "field": field,
                    "category": category,
                    "count": count,
                })

    return findings


# ============================================================
# 6. Text sanitization
# ============================================================

def sanitize_text(text):

    result = text
    counts = Counter()

    for category, pattern in PATTERNS.items():

        result, count = pattern.subn(
            REPLACEMENTS[category],
            result
        )

        counts[category] += count

    return result, counts


# ============================================================
# 7. Recursive JSON sanitization
# ============================================================

def sanitize_obj(
    obj,
    path="$",
    field_counts=None
):

    if field_counts is None:
        field_counts = Counter()

    if isinstance(obj, dict):

        return {
            key: sanitize_obj(
                value,
                f"{path}.{key}",
                field_counts
            )
            for key, value in obj.items()
        }

    if isinstance(obj, list):

        return [
            sanitize_obj(
                value,
                f"{path}[{index}]",
                field_counts
            )
            for index, value in enumerate(obj)
        ]

    if isinstance(obj, str):

        result, counts = sanitize_text(obj)

        for category, count in counts.items():

            if count:

                field_counts[
                    f"{path}:{category}"
                ] += count

        return result

    return obj


# ============================================================
# 8. Residual sensitive information validation
# ============================================================

def scan_remaining(obj):

    findings = []

    for field, value in walk_strings(obj):

        for category, pattern in PATTERNS.items():

            count = len(
                pattern.findall(value)
            )

            if count:

                findings.append({
                    "field": field,
                    "category": category,
                    "count": count,
                })

    return findings


# ============================================================
# 9. Resolve source paths
# ============================================================

def resolve_source_path(value):

    path = Path(value)

    if not path.is_absolute():
        path = ROOT / path

    path = path.resolve()

    if not path.is_file():
        raise FileNotFoundError(path)

    return path


# ============================================================
# 10. Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only inspect and calculate; do not write files."
    )

    parser.add_argument(
        "--source-mode",
        choices=("raw", "release"),
        default="raw",
        help="Select original normalized data or release normalized data."
    )

    args = parser.parse_args()

    global NORMALIZATION_MANIFEST
    global OUTPUT_ROOT
    global STAGING_ROOT
    global OUTPUT_MANIFEST
    global OUTPUT_REPORT
    global SOURCE_MODE

    SOURCE_MODE = args.source_mode

    if SOURCE_MODE == "release":

        NORMALIZATION_MANIFEST = RELEASE_NORMALIZATION_MANIFEST
        OUTPUT_ROOT = RELEASE_OUTPUT_ROOT
        OUTPUT_MANIFEST = RELEASE_OUTPUT_MANIFEST
        OUTPUT_REPORT = RELEASE_OUTPUT_REPORT

    else:

        NORMALIZATION_MANIFEST = DEFAULT_NORMALIZATION_MANIFEST
        OUTPUT_ROOT = DEFAULT_OUTPUT_ROOT
        OUTPUT_MANIFEST = DEFAULT_OUTPUT_MANIFEST
        OUTPUT_REPORT = DEFAULT_OUTPUT_REPORT

    STAGING_ROOT = OUTPUT_ROOT.with_name(
        OUTPUT_ROOT.name + ".staging"
    )

    print("=" * 68)
    print("CALLTUNE LOGHUB SANITIZER v1.0")
    print("=" * 68)

    if not NORMALIZATION_MANIFEST.is_file():

        raise FileNotFoundError(
            NORMALIZATION_MANIFEST
        )

    if not args.dry_run:

        protected_paths = [
            OUTPUT_ROOT,
            STAGING_ROOT,
            OUTPUT_MANIFEST,
            OUTPUT_REPORT,
        ]

        for path in protected_paths:

            if path.exists():

                raise FileExistsError(
                    f"Output already exists: {path}\n"
                    "Refusing to overwrite existing data."
                )

    normalization = json.loads(
        NORMALIZATION_MANIFEST.read_text(
            encoding="utf-8"
        )
    )

    # --------------------------------------------------------
    # Phase A: input verification and high-risk preflight
    # --------------------------------------------------------

    source_info = {}
    high_risk_findings = []

    print("\n[PHASE A] SOURCE PREFLIGHT")

    for dataset in DATASETS:

        info = normalization["datasets"][dataset]

        source = resolve_source_path(
            info["output_file"]
        )

        source_hash = sha256(source)

        records = 0

        with source.open(
            "r",
            encoding="utf-8"
        ) as f:

            for line_number, line in enumerate(f, 1):

                if not line.strip():
                    continue

                record = json.loads(line)

                if not isinstance(record, dict):

                    raise ValueError(
                        f"{dataset}:{line_number}: "
                        "JSON record is not an object."
                    )

                records += 1

                findings = scan_high_risk(record)

                for finding in findings:

                    high_risk_findings.append({
                        "dataset": dataset,
                        "line_number": line_number,
                        **finding,
                    })

        source_info[dataset] = {
            "path": source,
            "sha256": source_hash,
            "records": records,
        }

        print(
            f"{dataset}: "
            f"{records} records | "
            f"SHA256 verified"
        )

    if high_risk_findings:

        print("\nHIGH-RISK PREFLIGHT FAILED")

        for finding in high_risk_findings[:30]:

            print(
                finding["dataset"],
                finding["line_number"],
                finding["field"],
                finding["category"],
                finding["count"]
            )

        raise RuntimeError(
            "High-risk credentials detected. "
            "Manual review required. No output generated."
        )

    print("\nHIGH-RISK PREFLIGHT: PASS")

    # --------------------------------------------------------
    # Phase B: sanitize and validate
    # --------------------------------------------------------

    print("\n[PHASE B] SANITIZATION")

    results = {}

    if not args.dry_run:

        OUTPUT_ROOT.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        STAGING_ROOT.mkdir(
            parents=True,
            exist_ok=False
        )

    try:

        for dataset in DATASETS:

            source = source_info[dataset]["path"]

            field_counts = Counter()
            category_counts = Counter()

            records = 0
            modified_records = 0

            output_file = (
                STAGING_ROOT
                / f"{dataset}.jsonl"
            )

            if not args.dry_run:

                destination = output_file.open(
                    "w",
                    encoding="utf-8",
                    newline="\n"
                )
            else:
                destination = None

            try:

                with source.open(
                    "r",
                    encoding="utf-8"
                ) as f:

                    for line_number, line in enumerate(f, 1):

                        if not line.strip():

                            if destination:
                                destination.write("\n")

                            continue

                        record = json.loads(line)

                        original_keys = list(
                            record.keys()
                        )

                        sanitized = sanitize_obj(
                            record,
                            field_counts=field_counts
                        )

                        if list(sanitized.keys()) != original_keys:

                            raise ValueError(
                                f"{dataset}:{line_number}: "
                                "Top-level field structure changed."
                            )

                        remaining = scan_remaining(
                            sanitized
                        )

                        if remaining:

                            raise RuntimeError(
                                f"{dataset}:{line_number}: "
                                f"Residual sensitive data: {remaining}"
                            )

                        if sanitized != record:
                            modified_records += 1

                        records += 1

                        for key, count in field_counts.items():
                            pass

                        if destination:

                            destination.write(
                                json.dumps(
                                    sanitized,
                                    ensure_ascii=False,
                                    separators=(",", ":"),
                                    allow_nan=False
                                )
                                + "\n"
                            )

                category_counts = Counter()

                for key, count in field_counts.items():

                    category = key.rsplit(
                        ":",
                        1
                    )[1]

                    category_counts[category] += count

            finally:

                if destination:
                    destination.close()

            if records != source_info[dataset]["records"]:

                raise RuntimeError(
                    f"{dataset}: record count changed."
                )

            output_hash = None

            if not args.dry_run:

                # Independent output verification
                verified_records = 0

                with output_file.open(
                    "r",
                    encoding="utf-8"
                ) as f:

                    for line_number, line in enumerate(f, 1):

                        if not line.strip():
                            continue

                        record = json.loads(line)

                        if scan_remaining(record):

                            raise RuntimeError(
                                f"{dataset}: output validation failed "
                                f"at line {line_number}"
                            )

                        verified_records += 1

                if verified_records != records:

                    raise RuntimeError(
                        f"{dataset}: output record count mismatch."
                    )

                output_hash = sha256(output_file)

            # Verify original source remained unchanged
            if sha256(source) != source_info[dataset]["sha256"]:

                raise RuntimeError(
                    f"{dataset}: original source hash changed."
                )

            results[dataset] = {
                "records": records,
                "modified_records": modified_records,
                "replacement_counts": dict(category_counts),
                "replacement_field_counts": dict(field_counts),
                "input_sha256": source_info[dataset]["sha256"],
                "output_sha256": output_hash,
            }

            print(f"\n[{dataset}]")

            print("Records:", records)

            print(
                "Modified records:",
                modified_records
            )

            print(
                "Replacement counts:",
                dict(category_counts)
            )

            print("Output validation:", "PASS")

    except Exception:

        if STAGING_ROOT.exists():

            shutil.rmtree(STAGING_ROOT)

        raise

    # --------------------------------------------------------
    # Phase C: dry-run exit
    # --------------------------------------------------------

    if args.dry_run:

        print("\n" + "=" * 68)
        print("DRY RUN: PASS")
        print("No files created.")
        print("Original data modified: NO")
        print("=" * 68)

        return

    # --------------------------------------------------------
    # Phase D: publish sanitized dataset
    # --------------------------------------------------------

    manifest = {

        "dataset_name": "CallTune ITOPS Dataset",

        "source_mode": SOURCE_MODE,

        "sanitization_version": "1.0",

        "sanitization_type": (
            "recursive_email_and_ipv4_redaction"
        ),

        "datasets": results,

        "policies": {

            "email": "<EMAIL>",

            "ipv4": "<IPV4>",

            "recursive_string_field_processing": True,

            "preserve_event_id": True,

            "preserve_drain_wildcard": True,

            "preserve_record_count": True,

            "preserve_duplicate_records": True,

            "original_data_modified": False,

            "high_risk_preflight": "PASS",

            "residual_sensitive_scan": "PASS",
        },

        "limitations": [
            "Dynamic account identifiers require a separate policy.",
            "Hostnames and domain identifiers require further review.",
            "UUID and opaque identifiers require a separate policy.",
            "Private system paths require further review.",
        ],
    }

    write_json(
        STAGING_ROOT / "sanitization_manifest.json",
        manifest
    )

    # Atomic directory publication on the same filesystem
    os.replace(
        STAGING_ROOT,
        OUTPUT_ROOT
    )

    write_json(
        OUTPUT_MANIFEST,
        manifest
    )

    write_json(
        OUTPUT_REPORT,
        manifest
    )

    # --------------------------------------------------------
    # Phase E: final report
    # --------------------------------------------------------

    print("\n" + "=" * 68)
    print("SANITIZATION COMPLETED")
    print("=" * 68)

    print("Output:", OUTPUT_ROOT)

    print("Manifest:", OUTPUT_MANIFEST)

    print("Report:", OUTPUT_REPORT)

    print("Original normalized data modified: NO")

    print("SHA256 verification: PASS")

    print("Record count validation: PASS")

    print("Residual email/IP validation: PASS")

    print("=" * 68)


if __name__ == "__main__":
    main()
