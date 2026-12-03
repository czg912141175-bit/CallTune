from pathlib import Path
from collections import Counter
import ast
import copy
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]

SANITIZER_PATH = ROOT / "scripts/itops/sanitize_loghub.py"

SOURCE_ROOT = ROOT / "data/itops_v1/interim"

OUTPUT_ROOT = (
    ROOT /
    "data/itops_v1/processed/loghub_release_sanitized_v1"
)

MANIFEST_PATH = (
    ROOT /
    "data/itops_v1/manifests/"
    "loghub_release_sanitization_v1.json"
)

EMBEDDED_MANIFEST_PATH = (
    OUTPUT_ROOT / "sanitization_manifest.json"
)

REPORT_PATH = (
    ROOT /
    "reports/itops_v1/"
    "c23d11c3_exact_replay_audit.json"
)

EXPECTED_RECORDS = {
    "Linux": 2000,
    "OpenSSH": 2000,
    "OpenStack": 2000,
    "Apache": 2000,
}


def sha256_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def read_jsonl(path):

    records = []

    with path.open("r", encoding="utf-8-sig") as f:

        for line_no, line in enumerate(f, 1):

            if not line.strip():
                continue

            try:
                obj = json.loads(line)
            except Exception as exc:
                raise RuntimeError(
                    f"Invalid JSONL: {path.name}:{line_no}"
                ) from exc

            if not isinstance(obj, dict):
                raise RuntimeError(
                    f"Record is not a JSON object: "
                    f"{path.name}:{line_no}"
                )

            records.append(obj)

    return records


def load_production_functions():

    if not SANITIZER_PATH.is_file():
        raise RuntimeError("Production sanitizer missing")

    tree = ast.parse(
        SANITIZER_PATH.read_text(encoding="utf-8-sig"),
        filename=str(SANITIZER_PATH)
    )

    assignments = {}
    functions = {}

    for node in tree.body:

        if isinstance(node, ast.Assign):

            for target in node.targets:

                if isinstance(target, ast.Name):

                    if target.id in (
                        "PATTERNS",
                        "REPLACEMENTS"
                    ):
                        assignments[target.id] = node

        elif isinstance(node, ast.FunctionDef):

            if node.name in (
                "sanitize_text",
                "sanitize_obj"
            ):
                functions[node.name] = node

    required_assignments = {
        "PATTERNS",
        "REPLACEMENTS"
    }

    required_functions = {
        "sanitize_text",
        "sanitize_obj"
    }

    if set(assignments) != required_assignments:
        raise RuntimeError(
            "Production pattern definitions incomplete"
        )

    if set(functions) != required_functions:
        raise RuntimeError(
            "Production sanitization functions incomplete"
        )

    # Only execute the exact production definitions needed
    # for sanitization. Do not execute the production main().
    isolated_nodes = [
        ast.Import(
            names=[ast.alias(name="re")]
        ),
        ast.ImportFrom(
            module="collections",
            names=[ast.alias(name="Counter")],
            level=0
        ),
    ]

    for name in (
        "PATTERNS",
        "REPLACEMENTS"
    ):
        isolated_nodes.append(
            copy.deepcopy(assignments[name])
        )

    for name in (
        "sanitize_text",
        "sanitize_obj"
    ):
        isolated_nodes.append(
            copy.deepcopy(functions[name])
        )

    isolated_module = ast.Module(
        body=isolated_nodes,
        type_ignores=[]
    )

    ast.fix_missing_locations(isolated_module)

    namespace = {}

    exec(
        compile(
            isolated_module,
            str(SANITIZER_PATH),
            "exec"
        ),
        namespace
    )

    patterns = namespace["PATTERNS"]
    replacements = namespace["REPLACEMENTS"]

    if set(patterns) != set(replacements):
        raise RuntimeError(
            "Production patterns and replacements inconsistent"
        )

    if not callable(namespace["sanitize_obj"]):
        raise RuntimeError("Production sanitize_obj unavailable")

    if not callable(namespace["sanitize_text"]):
        raise RuntimeError("Production sanitize_text unavailable")

    return namespace


def walk_strings(obj):

    if isinstance(obj, dict):

        for value in obj.values():
            yield from walk_strings(value)

    elif isinstance(obj, list):

        for value in obj:
            yield from walk_strings(value)

    elif isinstance(obj, str):

        yield obj


def find_difference(a, b, path="$"):

    if type(a) is not type(b):
        return path

    if isinstance(a, dict):

        if set(a) != set(b):
            return path

        for key in a:

            result = find_difference(
                a[key],
                b[key],
                f"{path}.{key}"
            )

            if result:
                return result

        return None

    if isinstance(a, list):

        if len(a) != len(b):
            return path

        for index, (x, y) in enumerate(zip(a, b)):

            result = find_difference(
                x,
                y,
                f"{path}[{index}]"
            )

            if result:
                return result

        return None

    if a != b:
        return path

    return None


def find_source(name, expected_hash):

    candidates = sorted(
        SOURCE_ROOT.rglob(f"{name}.jsonl")
    )

    matches = [
        p for p in candidates
        if sha256_file(p) == expected_hash
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"{name}: expected exactly one source hash match, "
            f"found {len(matches)}"
        )

    return matches[0]


def audit_dataset(
    name,
    expected_records,
    metadata,
    production
):

    print("\n" + "-" * 68)
    print("DATASET:", name)
    print("-" * 68)

    source_path = find_source(
        name,
        metadata["input_sha256"]
    )

    output_path = OUTPUT_ROOT / f"{name}.jsonl"

    if not output_path.is_file():
        raise RuntimeError(f"Missing output: {name}")

    source_hash = sha256_file(source_path)
    output_hash = sha256_file(output_path)

    source_records = read_jsonl(source_path)
    output_records = read_jsonl(output_path)

    sanitize_obj = production["sanitize_obj"]
    patterns = production["PATTERNS"]

    field_counts = Counter()

    modified_records = 0
    exact_matches = 0

    mismatch_records = []

    residual_counts = Counter()

    actual_category_counts = Counter()

    record_count = min(
        len(source_records),
        len(output_records)
    )

    for index in range(record_count):

        source_record = source_records[index]
        output_record = output_records[index]

        # Execute the exact production recursive sanitizer.
        replayed_record = sanitize_obj(
            source_record,
            field_counts=field_counts
        )

        if replayed_record != source_record:
            modified_records += 1

        if replayed_record == output_record:

            exact_matches += 1

        else:

            if len(mismatch_records) < 20:

                mismatch_records.append({
                    "record_index": index + 1,
                    "first_difference": find_difference(
                        replayed_record,
                        output_record
                    )
                })

    # Aggregate category-level replacement counts
    for field, count in field_counts.items():

        category = field.rsplit(":", 1)[-1]

        actual_category_counts[category] += count

    # Scan the final output using production patterns
    for record in output_records:

        for value in walk_strings(record):

            for category, pattern in patterns.items():

                residual_counts[category] += len(
                    pattern.findall(value)
                )

    declared_field_counts = (
        metadata.get("replacement_field_counts", {})
    )

    actual_field_counts = dict(
        sorted(field_counts.items())
    )

    field_counts_match = (
        actual_field_counts ==
        dict(sorted(declared_field_counts.items()))
    )

    declared_category_counts = (
        metadata.get("replacement_counts", {})
    )

    category_checks = {}

    for category in patterns:

        actual = actual_category_counts.get(category, 0)

        declared = declared_category_counts.get(
            category, 0
        )

        category_checks[category] = (
            actual == declared
        )

    checks = {

        "source_hash_match":
            source_hash == metadata["input_sha256"],

        "output_hash_match":
            output_hash == metadata["output_sha256"],

        "record_count_match":
            (
                len(source_records) ==
                len(output_records) ==
                expected_records
            ),

        "manifest_record_count_match":
            metadata.get("records") == expected_records,

        "all_records_exact_replay":
            (
                exact_matches == expected_records
                and len(mismatch_records) == 0
                and len(source_records) == expected_records
                and len(output_records) == expected_records
            ),

        "modified_records_match":
            modified_records ==
            metadata.get("modified_records"),

        "field_level_counts_match":
            field_counts_match,

        "category_counts_match":
            all(category_checks.values()),

        "no_residual_sensitive_patterns":
            all(
                count == 0
                for count in residual_counts.values()
            ),
    }

    print("\n[1] RECORD STATISTICS")

    print("Source records:", len(source_records))
    print("Output records:", len(output_records))
    print("Expected records:", expected_records)
    print("Modified records:", modified_records)
    print("Exact replay matches:", exact_matches)

    print("\n[2] REPLACEMENT COUNTS")

    print(
        "Actual category counts:",
        dict(actual_category_counts)
    )

    print(
        "Manifest category counts:",
        declared_category_counts
    )

    print("\n[3] FIELD-LEVEL COUNTS")

    for field, count in sorted(actual_field_counts.items()):
        print(f"{field}: {count}")

    print("\n[4] RESIDUAL SCAN")

    print(dict(residual_counts))

    print("\n[5] VALIDATION")

    for key, passed in checks.items():

        print(
            f"[{'PASS' if passed else 'FAIL'}] "
            f"{key}: {passed}"
        )

    if mismatch_records:

        print("\n[REPLAY MISMATCH LOCATIONS]")

        for item in mismatch_records:
            print(item)

    status = (
        "PASS"
        if all(checks.values())
        else "REVIEW_REQUIRED"
    )

    return {

        "status": status,

        "checks": checks,

        "source_sha256": source_hash,
        "output_sha256": output_hash,

        "source_records": len(source_records),
        "output_records": len(output_records),

        "modified_records": modified_records,
        "exact_replay_matches": exact_matches,

        "replacement_counts": dict(actual_category_counts),

        "manifest_replacement_counts":
            declared_category_counts,

        "replacement_field_counts":
            actual_field_counts,

        "manifest_replacement_field_counts":
            declared_field_counts,

        "residual_counts": dict(residual_counts),

        "mismatch_records": mismatch_records,
        "mismatch_record_count":
            len(source_records) - exact_matches
            if len(source_records) >= exact_matches
            else 0,
    }


def main():

    print("=" * 72)
    print("CALLTUNE C2.3D.11C.3 EXACT REPLAY AUDIT")
    print("=" * 72)

    print("\n[1] LOAD PRODUCTION SANITIZATION FUNCTIONS")

    production = load_production_functions()

    print("[PASS] Production PATTERNS extracted")
    print("[PASS] Production REPLACEMENTS extracted")
    print("[PASS] Production sanitize_text extracted")
    print("[PASS] Production sanitize_obj extracted")
    print("[PASS] Production main() not executed")

    manifest = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8-sig")
    )

    embedded_manifest = json.loads(
        EMBEDDED_MANIFEST_PATH.read_text(
            encoding="utf-8-sig"
        )
    )

    manifest_equal = (
        manifest == embedded_manifest
    )

    print("\n[2] MANIFEST CONSISTENCY")

    print(
        "[PASS]" if manifest_equal else "[FAIL]",
        "Embedded/external manifest equality:",
        manifest_equal
    )

    if not manifest_equal:
        raise RuntimeError("Manifest mismatch")

    results = {}

    for name, expected in EXPECTED_RECORDS.items():

        results[name] = audit_dataset(
            name,
            expected,
            manifest["datasets"][name],
            production
        )

    overall = all(
        result["status"] == "PASS"
        for result in results.values()
    )

    report = {

        "audit": "C2.3D.11C.3",

        "status": (
            "PASS" if overall else "REVIEW_REQUIRED"
        ),

        "production_functions_used": [
            "PATTERNS",
            "REPLACEMENTS",
            "sanitize_text",
            "sanitize_obj"
        ],

        "production_main_executed": False,

        "manifest_consistency": manifest_equal,

        "datasets": results,

        "source_data_modified": False,
        "output_data_modified": False,

        "model_inference": False,
        "network_operations": False,
        "git_staging": False,
        "git_commit": False,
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

    print("\n" + "=" * 72)
    print("C2.3D.11C.3 SUMMARY")
    print("=" * 72)

    print("Datasets:", len(results))

    print(
        "Exact replay matches:",
        sum(
            x["exact_replay_matches"]
            for x in results.values()
        )
    )

    print(
        "Modified records:",
        sum(
            x["modified_records"]
            for x in results.values()
        )
    )

    print("Status:", report["status"])

    print(
        "Report:",
        REPORT_PATH.relative_to(ROOT)
    )

    print("Source data modified: NO")
    print("Output data modified: NO")
    print("Model inference: NO")
    print("Network operations: NO")
    print("Git staging: NO")
    print("Git commits: NO")

    print("=" * 72)

    if not overall:
        raise SystemExit(2)

    print("C2.3D.11C.3: PASS")


if __name__ == "__main__":
    main()
