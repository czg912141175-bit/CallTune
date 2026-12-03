"""Read-only sensitive-information audit for CallTune LogHub v1."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple


# The script lives at <repo>/scripts/itops/audit_loghub_sensitive.py.
ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = ROOT / "data/itops_v1/raw/public/loghub"
MANIFEST_PATH = ROOT / "data/itops_v1/manifests/loghub_normalization_v1.json"
OUTPUT_PATH = ROOT / "reports/itops_v1/loghub_sensitive_audit_v1.json"
DATASETS = ["Linux", "OpenSSH", "OpenStack", "Apache"]
MAX_SAMPLES_PER_SOURCE_CATEGORY = 4
MAX_EXCERPT_LENGTH = 220

# All patterns expose the actual candidate in a named group called `value`.
# This lets the report redact the value while retaining surrounding semantics.
PATTERNS: Dict[str, re.Pattern[str]] = {
    "credential_assignment": re.compile(
        r"(?i)\b(?:password|passwd|pwd|token|api[-_]?key|secret|"
        r"access[-_]?key)\s*[:=]\s*"
        r"(?P<value>\"[^\"]*\"|'[^']*'|[^\s,;]+)"
    ),
    "bearer_token": re.compile(
        r"(?i)\bBearer\s+(?P<value>[A-Za-z0-9._~+/=-]{8,})"
    ),
    "authorization_header": re.compile(
        r"(?i)\bAuthorization\s*[:=]\s*"
        r"(?P<value>(?:Basic|Digest)\s+[A-Za-z0-9+/=_-]{8,})"
    ),
    "private_key_marker": re.compile(
        r"(?P<value>-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----)"
    ),
    # Public keys are identifiers/material worth reviewing, but are not private keys.
    "ssh_public_key": re.compile(
        r"\b(?:ssh-rsa|ssh-ed25519|ecdsa-sha2-[A-Za-z0-9-]+)\s+"
        r"(?P<value>[A-Za-z0-9+/]{30,}={0,3})"
    ),
    "email": re.compile(
        r"(?i)(?<![A-Za-z0-9._%+-])"
        r"(?P<value>[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})"
        r"(?![A-Za-z0-9._%+-])"
    ),
    "ipv4": re.compile(
        r"(?<![\w.])(?P<value>(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
        r"(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3})(?![\w.])"
    ),
    "mac_address": re.compile(
        r"(?i)(?<![0-9a-f])(?P<value>(?:[0-9a-f]{2}[:-]){5}[0-9a-f]{2})(?![0-9a-f])"
    ),
    # Match only the account value. Do not consume phrases such as "Invalid user".
    "account_identifier": re.compile(
        r"(?i)(?:\b(?:invalid\s+user|failed\s+password\s+for"
        r"(?:\s+invalid\s+user)?)\s+|"
        r"\b(?:user(?:name)?|ruser|account|logname)\s*[:=]\s*"
        r"(?![A-Za-z_][A-Za-z0-9_-]*=))"
        r"(?P<value>[A-Za-z0-9_.@+-]+)"
    ),
    # Short hostnames in the syslog header used by the Linux/OpenSSH LogHub samples.
    "syslog_hostname": re.compile(
        r"(?i)^(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+"
        r"\d{1,2}\s+\d{2}:\d{2}:\d{2}\s+"
        r"(?P<value>[A-Za-z0-9][A-Za-z0-9.-]{0,62})"
        r"(?=\s+[A-Za-z0-9_.-]+(?:\([^)]*\))?(?:\[\d+\])?:)"
    ),
    # FQDNs only. Excludes path components and email-domain substrings.
    "domain_or_hostname": re.compile(
        r"(?i)(?<![\w@./-])(?P<value>(?:[A-Z0-9]"
        r"(?:[A-Z0-9-]{0,61}[A-Z0-9])?\.)+"
        r"(?:com|net|org|edu|gov|cn|io|local|internal|jp|uk|de|fr|au|info|biz|cloud|xyz))"
        r"(?![\w-])"
    ),
    # OpenStack commonly uses both canonical UUIDs and 32-hex opaque IDs.
    "uuid_or_opaque_id": re.compile(
        r"(?i)(?<![0-9a-f])(?P<value>(?:req-)?"
        r"(?:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|"
        r"[0-9a-f]{32}))(?![0-9a-f])"
    ),
    # Only clearly personal/private paths are flagged. Ordinary /etc paths are not.
    "private_path": re.compile(
        r"(?i)(?P<value>(?:/home/[^/\s]+|/root(?=$|[/\\\s\"'<>;,])|/Users/[^/\s]+|"
        r"[A-Z]:\\Users\\[^\\\s]+)(?:[/\\][^\s\"'<>;,]*)*)"
    ),
}

HIGH_RISK = {
    "credential_assignment",
    "bearer_token",
    "private_key_marker",
    "authorization_header",
}

PLACEHOLDER_RE = re.compile(
    r"(?i)^(?:<[^>]{1,80}>|\*+|redacted|\[redacted\]|null|none|n/a)$"
)
PRIVATE_KEY_BLOCK_RE = re.compile(
    r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"
    r".*?-----END (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----",
    re.DOTALL,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_placeholder(value: str) -> bool:
    """Ignore already-tokenized values and empty/non-value placeholders."""
    return bool(PLACEHOLDER_RE.fullmatch(value.strip()))


def _replace_named_value(match: re.Match[str], category: str) -> str:
    start, end = match.span("value")
    relative_start = start - match.start()
    relative_end = end - match.start()
    whole = match.group(0)
    return (
        whole[:relative_start]
        + f"<{category.upper()}>"
        + whole[relative_end:]
    )


def redact_excerpt(text: str) -> str:
    """Redact detected values in report excerpts without destroying event wording."""
    result = PRIVATE_KEY_BLOCK_RE.sub("<PRIVATE_KEY_BLOCK>", text)
    # Order matters: credentials and email are handled before generic identifiers.
    order = [
        "private_key_marker",
        "bearer_token",
        "authorization_header",
        "credential_assignment",
        "ssh_public_key",
        "email",
        "ipv4",
        "mac_address",
        "account_identifier",
        "syslog_hostname",
        "domain_or_hostname",
        "uuid_or_opaque_id",
        "private_path",
    ]
    for category in order:
        pattern = PATTERNS[category]

        def replacement(match: re.Match[str], cat: str = category) -> str:
            return _replace_named_value(match, cat)

        result = pattern.sub(replacement, result)
    return result[:MAX_EXCERPT_LENGTH]


def walk_strings(obj: Any, prefix: str = "$") -> Iterator[Tuple[str, str]]:
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from walk_strings(value, f"{prefix}.{key}")
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            yield from walk_strings(value, f"{prefix}[{index}]")
    elif isinstance(obj, str):
        yield prefix, obj


def scan_value(
    result: Dict[str, Any],
    source: str,
    record_id: Any,
    field: str,
    value: str,
) -> None:
    for category, pattern in PATTERNS.items():
        matches = [m for m in pattern.finditer(value) if not is_placeholder(m.group("value"))]
        if not matches:
            continue

        source_counts = result["counts"].setdefault(source, {})
        source_counts[category] = source_counts.get(category, 0) + len(matches)

        sample_key = f"{source}:{category}"
        current_sample_count = result["_sample_counts"].get(sample_key, 0)
        if current_sample_count < MAX_SAMPLES_PER_SOURCE_CATEGORY:
            result["samples"].append(
                {
                    "source": source,
                    "category": category,
                    "record_id": str(record_id),
                    "field": field,
                    "redacted_excerpt": redact_excerpt(value),
                }
            )
            result["_sample_counts"][sample_key] = current_sample_count + 1


def scan_raw_log(path: Path, result: Dict[str, Any]) -> int:
    count = 0
    with path.open("r", encoding="utf-8", errors="strict") as stream:
        for count, line in enumerate(stream, start=1):
            scan_value(result, "raw_log", count, "raw_log", line.rstrip("\r\n"))
    return count


def scan_csv(path: Path, source: str, result: Dict[str, Any]) -> int:
    count = 0
    with path.open("r", encoding="utf-8-sig", newline="", errors="strict") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        for count, row in enumerate(reader, start=1):
            for field, value in row.items():
                if value:
                    scan_value(result, source, count, str(field), str(value))
    return count


def scan_jsonl(path: Path, result: Dict[str, Any]) -> int:
    record_count = 0
    with path.open("r", encoding="utf-8", errors="strict") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            record_count += 1
            record_id = record.get("line_id", record_count) if isinstance(record, dict) else record_count
            for field, value in walk_strings(record):
                scan_value(result, "normalized_jsonl", record_id, field, value)
    return record_count


def resolve_manifest_output(info: Dict[str, Any]) -> Path:
    output_file = info.get("output_file")
    if not isinstance(output_file, str) or not output_file.strip():
        raise ValueError("Manifest dataset entry is missing a valid output_file")
    path = (ROOT / output_file).resolve()
    # Prevent malformed manifest paths from escaping the repository.
    try:
        path.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"Manifest output_file escapes repository: {output_file}") from exc
    return path


def main() -> None:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(MANIFEST_PATH)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("datasets"), dict):
        raise ValueError("Invalid normalization manifest: expected a datasets object")

    report: Dict[str, Any] = {
        "audit_version": "1.1",
        "audit_type": "read_only_sensitive_information_scan",
        "automatic_modification": False,
        "datasets": {},
        "interpretation": {
            "counts_are_occurrences_not_unique_entities": True,
            "findings_require_manual_review": True,
            "ip_addresses_are_identifiers_not_automatically_secrets": True,
            "uuid_or_opaque_id_is_a_candidate_identifier": True,
            "ordinary_system_paths_are_not_flagged_as_private_paths": True,
            "original_data_was_not_modified": True,
            "scanner_is_heuristic_and_does_not_prove_absence_of_sensitive_data": True,
        },
    }

    print("=" * 65)
    print("CALLTUNE LOGHUB SENSITIVE INFORMATION AUDIT v1.1")
    print("=" * 65)

    for dataset in DATASETS:
        print(f"\n[{dataset}]")
        if dataset not in manifest["datasets"]:
            raise KeyError(f"Dataset missing from manifest: {dataset}")

        base = RAW_ROOT / dataset / f"{dataset}_2k"
        normalized_path = resolve_manifest_output(manifest["datasets"][dataset])
        files = {
            "raw_log": Path(str(base) + ".log"),
            "structured_csv": Path(str(base) + ".log_structured.csv"),
            "templates_csv": Path(str(base) + ".log_templates.csv"),
            "normalized_jsonl": normalized_path,
        }

        result: Dict[str, Any] = {
            "records_scanned": {},
            "source_sha256": {},
            "counts": {},
            "high_risk_occurrences": 0,
            "samples": [],
            "_sample_counts": {},
        }

        for source_name, path in files.items():
            if not path.is_file():
                raise FileNotFoundError(f"{dataset}: missing {source_name}: {path}")
            result["source_sha256"][source_name] = sha256(path)

        result["records_scanned"]["raw_log"] = scan_raw_log(files["raw_log"], result)
        result["records_scanned"]["structured_csv"] = scan_csv(
            files["structured_csv"], "structured_csv", result
        )
        result["records_scanned"]["templates_csv"] = scan_csv(
            files["templates_csv"], "templates_csv", result
        )
        result["records_scanned"]["normalized_jsonl"] = scan_jsonl(
            files["normalized_jsonl"], result
        )

        result["high_risk_occurrences"] = sum(
            count
            for categories in result["counts"].values()
            for category, count in categories.items()
            if category in HIGH_RISK
        )
        result.pop("_sample_counts")
        report["datasets"][dataset] = result

        print("  Records:", result["records_scanned"])
        for source, categories in result["counts"].items():
            print(f"\n  {source}:")
            for category, count in sorted(categories.items()):
                print(f"    {category}: {count}")
        print("\n  High-risk occurrences:", result["high_risk_occurrences"])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("SENSITIVE AUDIT SCAN COMPLETED")
    print("Report:", OUTPUT_PATH)
    print("Original data modified: NO")
    print("=" * 65)


if __name__ == "__main__":
    main()
