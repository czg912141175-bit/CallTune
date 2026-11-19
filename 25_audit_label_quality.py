import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent

DATASETS = {
    "v0": ROOT / "data" / "sft_pilot_v0" / "train_messages.jsonl",
    "v1.1": ROOT / "data" / "sft_pilot_v1_1" / "train_messages.jsonl",
}

UNIT_FIELDS = ["value", "from_unit", "to_unit"]

issues = []


def load_jsonl(path):
    records = []

    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path}, line {line_no}: {exc}"
                )

    return records


def get_content(record, role):
    messages = record.get("messages", [])

    matches = [
        m for m in messages
        if m.get("role") == role
    ]

    if len(matches) != 1:
        return None

    return matches[0].get("content")


def add_issue(dataset, record, issue_type, detail):
    issues.append({
        "dataset": dataset,
        "id": record.get("id"),
        "type": issue_type,
        "detail": detail,
        "question": get_content(record, "user")
    })


def audit_record(dataset, record):

    raw = get_content(record, "assistant")

    if not isinstance(raw, str):
        add_issue(
            dataset, record,
            "ASSISTANT_CONTENT_INVALID",
            repr(raw)
        )
        return

    try:
        target = json.loads(raw)
    except json.JSONDecodeError:
        add_issue(
            dataset, record,
            "TARGET_JSON_INVALID",
            raw
        )
        return

    action = target.get("action")
    tool = target.get("tool")
    args = target.get("arguments")
    missing = target.get("missing")

    if not isinstance(args, dict):
        add_issue(
            dataset, record,
            "ARGUMENTS_NOT_DICT",
            repr(args)
        )
        return

    if not isinstance(missing, list):
        add_issue(
            dataset, record,
            "MISSING_NOT_LIST",
            repr(missing)
        )
        return

    # =========================================
    # Weather lookup
    # =========================================

    if tool == "weather_lookup":

        if action == "call":

            city = args.get("city")

            if not isinstance(city, str) or not city.strip():
                add_issue(
                    dataset, record,
                    "WEATHER_CITY_EMPTY",
                    repr(city)
                )

            elif any(ch.isspace() for ch in city):
                add_issue(
                    dataset, record,
                    "WEATHER_CITY_WHITESPACE",
                    repr(city)
                )

            if missing:
                add_issue(
                    dataset, record,
                    "WEATHER_CALL_HAS_MISSING",
                    repr(missing)
                )

        elif action == "clarify":

            if args != {} or missing != ["city"]:
                add_issue(
                    dataset, record,
                    "WEATHER_CLARIFY_SCHEMA",
                    {
                        "arguments": args,
                        "missing": missing
                    }
                )

        else:
            add_issue(
                dataset, record,
                "WEATHER_ACTION_INVALID",
                action
            )

    # =========================================
    # Unit converter
    # =========================================

    if tool == "unit_converter":

        absent = [
            field for field in UNIT_FIELDS
            if field not in args
            or args[field] is None
            or (
                isinstance(args[field], str)
                and not args[field].strip()
            )
        ]

        if len(set(missing)) != len(missing):
            add_issue(
                dataset, record,
                "UNIT_MISSING_DUPLICATE",
                repr(missing)
            )

        if set(missing) != set(absent):
            add_issue(
                dataset, record,
                "UNIT_MISSING_MISMATCH",
                {
                    "arguments": args,
                    "expected_missing": absent,
                    "actual_missing": missing
                }
            )

        if action == "call":

            if absent or missing:
                add_issue(
                    dataset, record,
                    "UNIT_CALL_INCOMPLETE",
                    {
                        "arguments": args,
                        "missing": missing
                    }
                )

        elif action == "clarify":

            if not absent:
                add_issue(
                    dataset, record,
                    "UNIT_CLARIFY_WITHOUT_MISSING",
                    args
                )

        else:
            add_issue(
                dataset, record,
                "UNIT_ACTION_INVALID",
                action
            )

        # 检查单位取值
        for field in ["from_unit", "to_unit"]:

            value = args.get(field)

            if value is not None and value not in ["m", "km"]:
                add_issue(
                    dataset, record,
                    "UNIT_VALUE_INVALID",
                    {
                        "field": field,
                        "value": value
                    }
                )

        # 检查数值
        value = args.get("value")

        if value is not None:
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
            ):
                add_issue(
                    dataset, record,
                    "UNIT_NUMERIC_VALUE_INVALID",
                    repr(value)
                )


def audit_dataset(name, path):

    print("\n" + "=" * 70)
    print("DATASET:", name)
    print("=" * 70)

    records = load_jsonl(path)

    ids = [r.get("id") for r in records]

    duplicates = [
        item for item, count in Counter(ids).items()
        if count > 1
    ]

    print("Total:", len(records))
    print("Unique IDs:", len(set(ids)))
    print("Duplicate IDs:", duplicates)

    if duplicates:
        for item in duplicates:
            issues.append({
                "dataset": name,
                "id": item,
                "type": "DUPLICATE_ID",
                "detail": "Duplicate ID"
            })

    for record in records:
        audit_record(name, record)

    print("Audit completed.")

    return records


# =============================================
# Main
# =============================================

datasets = {}

for name, path in DATASETS.items():

    if not path.is_file():
        raise FileNotFoundError(path)

    datasets[name] = audit_dataset(name, path)


# =============================================
# v0 / v1.1 consistency
# =============================================

v0_map = {
    r["id"]: r for r in datasets["v0"]
}

v11_map = {
    r["id"]: r for r in datasets["v1.1"]
}

common_ids = set(v0_map) & set(v11_map)

changed = [
    item for item in common_ids
    if v0_map[item] != v11_map[item]
]

added = set(v11_map) - set(v0_map)
removed = set(v0_map) - set(v11_map)

print("\n" + "=" * 70)
print("VERSION CONSISTENCY")
print("=" * 70)

print("Common IDs:", len(common_ids))
print("Changed original records:", len(changed))
print("Added records:", len(added))
print("Removed records:", len(removed))

if changed:
    print("Changed IDs:", sorted(changed))

if added:
    print("Added IDs:", sorted(added))

# =============================================
# Final report
# =============================================

print("\n" + "=" * 70)
print("LABEL QUALITY AUDIT REPORT")
print("=" * 70)

counter = Counter(
    item["type"] for item in issues
)

print("Total issues:", len(issues))

for name, count in counter.items():
    print(f"{name}: {count}")

for index, item in enumerate(issues, 1):

    print("\n" + "-" * 60)
    print("Issue:", index)
    print("Dataset:", item["dataset"])
    print("ID:", item["id"])
    print("Type:", item["type"])
    print("Detail:", json.dumps(
        item["detail"],
        ensure_ascii=False
    ))
    print("Question:", item.get("question"))

print("\n" + "=" * 70)

if not issues and not changed and not removed:
    print("LABEL QUALITY AUDIT: PASS")
else:
    print("LABEL QUALITY AUDIT: NEEDS REVIEW")

print("=" * 70)
