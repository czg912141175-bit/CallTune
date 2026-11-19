
import json
from pathlib import Path
from collections import Counter, defaultdict

FILES = {
    "v0": Path("data/sft_pilot_v0/train_messages.jsonl"),
    "v1.1": Path("data/sft_pilot_v1_1/train_messages.jsonl")
}


def load_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


def get_target(record):
    messages = record["messages"]

    assistant = [
        m for m in messages
        if m["role"] == "assistant"
    ]

    assert len(assistant) == 1

    return json.loads(assistant[0]["content"])


datasets = {}

for name, path in FILES.items():

    records = load_jsonl(path)
    datasets[name] = records

    print("\n" + "=" * 75)
    print("DATASET:", name)
    print("TOTAL:", len(records))
    print("=" * 75)

    action_counts = Counter()
    tool_counts = Counter()

    weather_groups = Counter()
    unit_groups = Counter()

    weather_records = []
    unit_records = []

    for r in records:

        target = get_target(r)

        action = target.get("action")
        tool = target.get("tool")
        args = target.get("arguments", {})
        missing = target.get("missing", [])

        action_counts[action] += 1
        tool_counts[(action, tool)] += 1

        if tool == "weather_lookup":

            weather_records.append((r, target))

            if action == "clarify" and "city" in missing:
                group = "clarify_city"

            elif action == "call" and args.get("city"):
                group = "call_with_city"

            else:
                group = "other_or_anomaly"

            weather_groups[group] += 1

        elif tool == "unit_converter":

            unit_records.append((r, target))

            if action == "clarify":

                if "from_unit" in missing:
                    group = "clarify_from_unit"

                elif "to_unit" in missing:
                    group = "clarify_to_unit"

                else:
                    group = "other_clarify"

            elif action == "call":
                group = "complete_call"

            else:
                group = "other_or_anomaly"

            unit_groups[group] += 1

    print("\n--- Action Distribution ---")
    print(action_counts)

    print("\n--- Tool Distribution ---")

    for key, count in sorted(
        tool_counts.items(),
        key=lambda x: str(x[0])
    ):
        print(key, count)

    print("\n--- Weather Distribution ---")
    print("Weather Total:", len(weather_records))
    print(weather_groups)

    print("\n--- Unit Distribution ---")
    print("Unit Total:", len(unit_records))
    print(unit_groups)

    print("\n--- Weather Samples ---")

    for r, target in weather_records:

        print(
            r["id"],
            "|",
            target["action"],
            "|",
            "Question:", r["messages"][1]["content"],
            "|",
            "Target:", json.dumps(
                target,
                ensure_ascii=False
            )
        )

    print("\n--- Unit Samples ---")

    for r, target in unit_records:

        print(
            r["id"],
            "|",
            target["action"],
            "|",
            "Question:", r["messages"][1]["content"],
            "|",
            "Target:", json.dumps(
                target,
                ensure_ascii=False
            )
        )


# Compare original data with augmented data

print("\n" + "=" * 75)
print("v0 vs v1.1 DATASET COMPARISON")
print("=" * 75)

v0_map = {
    r["id"]: r
    for r in datasets["v0"]
}

v11_map = {
    r["id"]: r
    for r in datasets["v1.1"]
}

common_ids = set(v0_map) & set(v11_map)

unchanged = sum(
    v0_map[i]["messages"] == v11_map[i]["messages"]
    for i in common_ids
)

new_ids = set(v11_map) - set(v0_map)
removed_ids = set(v0_map) - set(v11_map)

print("Original IDs:", len(v0_map))
print("V1.1 IDs:", len(v11_map))
print("Common IDs:", len(common_ids))
print("Unchanged Original Records:", unchanged)
print("New Records:", len(new_ids))
print("Removed Records:", len(removed_ids))

print("\nNew IDs:")
for i in sorted(new_ids):
    print(i)

assert len(v0_map) == len(datasets["v0"])
assert len(v11_map) == len(datasets["v1.1"])
assert unchanged == len(v0_map)
assert len(new_ids) == 16
assert not removed_ids

print("\nALL DATASET AUDIT CHECKS PASSED")
