
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re

from collections import Counter
from datetime import datetime
from pathlib import Path


# ============================================================
# 1. Project configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_RAW_ROOT = (
    PROJECT_ROOT
    / "data"
    / "itops_v1"
    / "raw"
    / "public"
    / "loghub"
)

RELEASE_RAW_ROOT = (
    PROJECT_ROOT
    / "data"
    / "itops_v1"
    / "release_source"
    / "loghub"
)

DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "itops_v1"
    / "interim"
    / "loghub_normalized"
)

RELEASE_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "itops_v1"
    / "interim"
    / "release_loghub_normalized"
)

DEFAULT_MANIFEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "itops_v1"
    / "manifests"
    / "loghub_normalization_v1.json"
)

RELEASE_MANIFEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "itops_v1"
    / "manifests"
    / "loghub_release_normalization_v1.json"
)

RAW_ROOT = DEFAULT_RAW_ROOT
OUTPUT_ROOT = DEFAULT_OUTPUT_ROOT
MANIFEST_PATH = DEFAULT_MANIFEST_PATH

SOURCE_RELATIVE_ROOT = "data/itops_v1/raw/public/loghub"
SOURCE_MODE = "raw"

DATASETS = [
    "Linux",
    "OpenSSH",
    "OpenStack",
    "Apache",
]

EXPECTED_RECORDS = 2000

SCHEMA_VERSION = "calltune.itops.v1.0"


# ============================================================
# 2. Utility functions
# ============================================================

def clean(value):

    if value is None:
        return None

    value = str(value).strip()

    return value if value else None


def to_int(value):

    value = clean(value)

    if value is None:
        return None

    try:
        return int(value)

    except ValueError:
        return None


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_raw_lines(path):

    with open(
        path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        return [
            line.rstrip("\r\n")
            for line in f
        ]


def read_csv_rows(path):

    with open(
        path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        if not reader.fieldnames:
            raise ValueError(
                f"CSV header missing: {path}"
            )

        rows = list(reader)

    return rows


def relative_path(path):

    return path.relative_to(
        PROJECT_ROOT
    ).as_posix()


# ============================================================
# 3. Timestamp normalization
# ============================================================

def normalize_timestamp(dataset, row):

    if dataset == "Linux":

        month = clean(row.get("Month"))
        day = clean(row.get("Date"))
        time = clean(row.get("Time"))

        raw = f"{month} {day} {time}"

        return {
            "timestamp": None,
            "timestamp_raw": raw,
            "timestamp_precision": "year_unknown",
            "timestamp_year_missing": True,
        }

    if dataset == "OpenSSH":

        month = clean(row.get("Date"))
        day = clean(row.get("Day"))
        time = clean(row.get("Time"))

        raw = f"{month} {day} {time}"

        return {
            "timestamp": None,
            "timestamp_raw": raw,
            "timestamp_precision": "year_unknown",
            "timestamp_year_missing": True,
        }

    if dataset == "OpenStack":

        date = clean(row.get("Date"))
        time = clean(row.get("Time"))

        raw = f"{date} {time}"

        dt = datetime.fromisoformat(
            f"{date}T{time}"
        )

        return {
            "timestamp": dt.isoformat(
                timespec="milliseconds"
            ),
            "timestamp_raw": raw,
            "timestamp_precision": "millisecond",
            "timestamp_year_missing": False,
        }

    if dataset == "Apache":

        raw = clean(row.get("Time"))

        dt = datetime.strptime(
            raw,
            "%a %b %d %H:%M:%S %Y"
        )

        return {
            "timestamp": dt.isoformat(
                timespec="seconds"
            ),
            "timestamp_raw": raw,
            "timestamp_precision": "second",
            "timestamp_year_missing": False,
        }

    raise ValueError(
        f"Unknown dataset: {dataset}"
    )


# ============================================================
# 4. Extract process information
# ============================================================

PROCESS_PATTERN = re.compile(
    r"(?P<process>[A-Za-z0-9_.-]+)"
    r"(?:\([^)]*\))?"
    r"\[(?P<pid>\d+)\]:"
)


def extract_process(raw_log):

    match = PROCESS_PATTERN.search(raw_log)

    if not match:
        return None

    return match.group("process")


# ============================================================
# 5. OpenStack HTTP field extraction
# ============================================================

HTTP_PATTERN = re.compile(
    r'^\s*(?P<client_ip>\S+)\s+'
    r'"(?P<method>\S+)\s+'
    r'(?P<path>\S+)\s+'
    r'(?P<version>HTTP/\d+(?:\.\d+)?)"\s+'
    r'status:\s*(?P<status>\d{3})\s+'
    r'len:\s*(?P<length>\d+)\s+'
    r'time:\s*(?P<latency>\d+(?:\.\d+)?)'
)


def extract_openstack_attributes(row):

    content = clean(row.get("Content")) or ""

    addr = clean(row.get("ADDR")) or ""

    attributes = {
        "log_record": clean(
            row.get("Logrecord")
        ),
        "source_context": addr,
    }

    request_match = re.match(
        r"(req-[0-9a-fA-F-]+)",
        addr
    )

    if request_match:

        attributes["request_id"] = (
            request_match.group(1)
        )

    match = HTTP_PATTERN.match(content)

    if match:

        data = match.groupdict()

        attributes.update({
            "client_ip": data["client_ip"],
            "http_method": data["method"],
            "request_path": data["path"],
            "http_version": data["version"],
            "http_status": int(data["status"]),
            "response_bytes": int(data["length"]),
            "latency_seconds": float(data["latency"]),
        })

    return attributes


# ============================================================
# 6. Build template dictionary
# ============================================================

def build_template_map(template_rows):

    template_map = {}

    for row in template_rows:

        event_id = clean(
            row.get("EventId")
        )

        event_template = clean(
            row.get("EventTemplate")
        )

        if not event_id:
            raise ValueError(
                "Empty EventId in template CSV"
            )

        if event_id in template_map:

            if template_map[event_id] != event_template:

                raise ValueError(
                    f"Conflicting template: {event_id}"
                )

        template_map[event_id] = event_template

    return template_map


# ============================================================
# 7. Dataset-specific field mapping
# ============================================================

def map_source_fields(dataset, row, raw_log):

    attributes = {}

    if dataset == "Linux":

        process = extract_process(raw_log)

        return {
            "host": clean(row.get("Level")),
            "service": process,
            "process": process,
            "pid": to_int(row.get("PID")),
            "severity": None,
            "component": clean(
                row.get("Component")
            ),
            "attributes": attributes,
        }

    if dataset == "OpenSSH":

        process = extract_process(raw_log)

        return {
            "host": clean(row.get("Component")),
            "service": process,
            "process": process,
            "pid": to_int(row.get("Pid")),
            "severity": None,
            "component": process,
            "attributes": attributes,
        }

    if dataset == "OpenStack":

        log_record = clean(
            row.get("Logrecord")
        )

        service = None

        if log_record:
            service = log_record.split(".", 1)[0]

        attributes = extract_openstack_attributes(
            row
        )

        return {
            "host": None,
            "service": service,
            "process": None,
            "pid": to_int(row.get("Pid")),
            "severity": clean(
                row.get("Level")
            ),
            "component": clean(
                row.get("Component")
            ),
            "attributes": attributes,
        }

    if dataset == "Apache":

        return {
            "host": None,
            "service": None,
            "process": None,
            "pid": None,
            "severity": clean(
                row.get("Level")
            ),
            "component": None,
            "attributes": attributes,
        }

    raise ValueError(
        f"Unknown dataset: {dataset}"
    )


# ============================================================
# 8. Build canonical record
# ============================================================

def build_record(
    dataset,
    row,
    raw_log,
    template_map
):

    line_id = to_int(
        row.get("LineId")
    )

    if line_id is None:
        raise ValueError(
            f"{dataset}: invalid LineId"
        )

    event_id = clean(
        row.get("EventId")
    )

    event_template = clean(
        row.get("EventTemplate")
    )

    if not event_id:
        raise ValueError(
            f"{dataset}:{line_id}: missing EventId"
        )

    if event_id not in template_map:
        raise ValueError(
            f"{dataset}:{line_id}: "
            f"EventId not found in templates: {event_id}"
        )

    if template_map[event_id] != event_template:

        raise ValueError(
            f"{dataset}:{line_id}: "
            f"EventTemplate mismatch: {event_id}"
        )

    timestamp_info = normalize_timestamp(
        dataset,
        row
    )

    source_info = map_source_fields(
        dataset,
        row,
        raw_log
    )

    record = {

        "schema_version": SCHEMA_VERSION,

        "record_id": (
            f"loghub:{dataset}:{line_id:06d}"
        ),

        "source": "LogHub",

        "source_dataset": dataset,

        "source_file": (
            f"{SOURCE_RELATIVE_ROOT}/"
            f"{dataset}/{dataset}_2k.log"
        ),

        "source_structured_file": (
            f"{SOURCE_RELATIVE_ROOT}/"
            f"{dataset}/{dataset}_2k.log_structured.csv"
        ),

        "source_templates_file": (
            f"{SOURCE_RELATIVE_ROOT}/"
            f"{dataset}/{dataset}_2k.log_templates.csv"
        ),

        "line_id": line_id,

        "raw_log": raw_log,

        **timestamp_info,

        "host": source_info["host"],

        "service": source_info["service"],

        "process": source_info["process"],

        "pid": source_info["pid"],

        "severity": source_info["severity"],

        "component": source_info["component"],

        "content": clean(
            row.get("Content")
        ),

        "event_id": event_id,

        "event_template": event_template,

        "attributes": source_info["attributes"],

        # No verified labels are provided
        # by the current LogHub files.

        "event_type": None,

        "security_signal": None,

        "anomaly_label": None,

        "root_cause": None,

        "evidence": [],

        "label_source": "unlabeled",

        "label_confidence": None,

        # Preserve original structured CSV fields
        # for traceability and future reprocessing.

        "source_fields": dict(row),
    }

    return record


# ============================================================
# 9. Process one dataset
# ============================================================

def process_dataset(dataset):

    print("\n" + "=" * 60)
    print(f"PROCESSING: {dataset}")
    print("=" * 60)

    dataset_root = RAW_ROOT / dataset

    raw_path = (
        dataset_root
        / f"{dataset}_2k.log"
    )

    structured_path = (
        dataset_root
        / f"{dataset}_2k.log_structured.csv"
    )

    templates_path = (
        dataset_root
        / f"{dataset}_2k.log_templates.csv"
    )

    for path in [
        raw_path,
        structured_path,
        templates_path,
    ]:

        if not path.is_file():

            raise FileNotFoundError(
                f"Required source file missing: {path}"
            )

    raw_lines = read_raw_lines(
        raw_path
    )

    structured_rows = read_csv_rows(
        structured_path
    )

    template_rows = read_csv_rows(
        templates_path
    )

    # --------------------------------------------------------
    # Count validation
    # --------------------------------------------------------

    if len(raw_lines) != EXPECTED_RECORDS:

        raise ValueError(
            f"{dataset}: expected "
            f"{EXPECTED_RECORDS} raw lines, "
            f"got {len(raw_lines)}"
        )

    if len(structured_rows) != len(raw_lines):

        raise ValueError(
            f"{dataset}: raw/structured count mismatch"
        )

    template_map = build_template_map(
        template_rows
    )

    records = []

    # --------------------------------------------------------
    # One structured row = one normalized record
    # --------------------------------------------------------

    for index, row in enumerate(
        structured_rows,
        start=1
    ):

        line_id = to_int(
            row.get("LineId")
        )

        if line_id != index:

            raise ValueError(
                f"{dataset}: LineId alignment error "
                f"at row {index}, got {line_id}"
            )

        raw_log = raw_lines[index - 1]

        record = build_record(
            dataset,
            row,
            raw_log,
            template_map
        )

        records.append(record)

    # --------------------------------------------------------
    # Duplicate analysis; do not remove duplicates
    # --------------------------------------------------------

    # --------------------------------------------------------
    # Duplicate analysis; do not remove duplicates
    # --------------------------------------------------------

    raw_log_counter = Counter(
        record["raw_log"]
        for record in records
    )

    duplicate_raw_log_groups = sum(
        1
        for count in raw_log_counter.values()
        if count > 1
    )

    records_in_duplicate_raw_log_groups = sum(
        count
        for count in raw_log_counter.values()
        if count > 1
    )

    excess_duplicate_raw_log_records = sum(
        count - 1
        for count in raw_log_counter.values()
        if count > 1
    )

    severity_distribution = dict(
        Counter(
            record["severity"] or "<NULL>"
            for record in records
        )
    )

    event_distribution = dict(
        Counter(
            record["event_id"]
            for record in records
        )
    )

    # --------------------------------------------------------
    # Write normalized JSONL
    # --------------------------------------------------------

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_ROOT
        / f"{dataset}.jsonl"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
        newline="\n"
    ) as f:

        for record in records:

            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                )
                + "\n"
            )

    output_sha256 = sha256_file(
        output_path
    )

    summary = {

        "dataset": dataset,

        "raw_records": len(raw_lines),

        "structured_records": len(structured_rows),

        "normalized_records": len(records),

        "template_count": len(template_map),

        "alignment": "PASS",

        "template_validation": "PASS",

        "duplicate_analysis": {

            "duplicate_raw_log_groups": (
                duplicate_raw_log_groups
            ),

            "records_in_duplicate_raw_log_groups": (
                records_in_duplicate_raw_log_groups
            ),

            "excess_duplicate_raw_log_records": (
                excess_duplicate_raw_log_records
            ),
        },

        "severity_distribution": (
            severity_distribution
        ),

        "event_distribution": (
            event_distribution
        ),

        "year_missing_records": sum(
            1
            for record in records
            if record["timestamp_year_missing"]
        ),

        "source_sha256": {

            "raw": sha256_file(raw_path),

            "structured": sha256_file(
                structured_path
            ),

            "templates": sha256_file(
                templates_path
            ),
        },

        "output_file": relative_path(
            output_path
        ),

        "output_sha256": output_sha256,
    }

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2
        )
    )

    return summary


# ============================================================
# 10. Main
# ============================================================

def main():

    global RAW_ROOT
    global OUTPUT_ROOT
    global MANIFEST_PATH
    global SOURCE_RELATIVE_ROOT
    global SOURCE_MODE

    parser = argparse.ArgumentParser(
        description="CallTune LogHub normalization"
    )

    parser.add_argument(
        "--source-mode",
        choices=("raw", "release"),
        default="raw",
        help="Select original raw data or sanitized release source."
    )

    args = parser.parse_args()

    SOURCE_MODE = args.source_mode

    if SOURCE_MODE == "release":

        RAW_ROOT = RELEASE_RAW_ROOT
        OUTPUT_ROOT = RELEASE_OUTPUT_ROOT
        MANIFEST_PATH = RELEASE_MANIFEST_PATH

        SOURCE_RELATIVE_ROOT = (
            "data/itops_v1/release_source/loghub"
        )

    else:

        RAW_ROOT = DEFAULT_RAW_ROOT
        OUTPUT_ROOT = DEFAULT_OUTPUT_ROOT
        MANIFEST_PATH = DEFAULT_MANIFEST_PATH

        SOURCE_RELATIVE_ROOT = (
            "data/itops_v1/raw/public/loghub"
        )

    if not RAW_ROOT.is_dir():

        raise FileNotFoundError(
            f"LogHub root not found: {RAW_ROOT}"
        )

    print("=" * 60)
    print("CallTune LogHub Normalization")
    print("=" * 60)

    summaries = {}

    for dataset in DATASETS:

        summaries[dataset] = process_dataset(
            dataset
        )

    # --------------------------------------------------------
    # License and citation metadata
    # --------------------------------------------------------

    license_notice = (
        "The datasets are freely available for "
        "research or academic work. For any usage "
        "or distribution, refer to "
        "https://github.com/logpai/loghub "
        "and cite the Loghub paper where applicable. "
        "The license notice shall be included "
        "in all copies of the datasets."
    )

    citation = (
        "Jieming Zhu, Shilin He, Pinjia He, "
        "Jinyang Liu, Michael R. Lyu. "
        "Loghub: A Large Collection of System Log "
        "Datasets for AI-driven Log Analytics. "
        "IEEE International Symposium on Software "
        "Reliability Engineering (ISSRE), 2023."
    )

    manifest = {

        "schema_version": SCHEMA_VERSION,

        "source_mode": SOURCE_MODE,

        "source_root": relative_path(RAW_ROOT),

        "source": "LogHub",

        "repository": (
            "https://github.com/logpai/loghub"
        ),

        "license_notice": license_notice,

        "citation": citation,

        "normalization_policy": {

            "one_structured_row_one_record": True,

            "raw_log_preserved": True,

            "source_fields_preserved": True,

            "templates_used_as_lookup": True,

            "event_id_is_not_anomaly_label": True,

            "duplicates_removed": False,

            "year_inferred_without_evidence": False,

            "unverified_labels_assigned": False,
        },

        "datasets": summaries,

        "total_normalized_records": sum(
            item["normalized_records"]
            for item in summaries.values()
        ),
    }

    MANIFEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        MANIFEST_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            manifest,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 60)

    print(
        "TOTAL NORMALIZED RECORDS:",
        manifest["total_normalized_records"]
    )

    print(
        "MANIFEST:",
        relative_path(MANIFEST_PATH)
    )

    print(
        "NORMALIZATION: SUCCESS"
    )

    print("=" * 60)


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print("\nNORMALIZATION FAILED")
        print(type(exc).__name__, str(exc))

        raise
