import json
import math
import copy
import hashlib
import argparse
import shutil

from pathlib import Path
from collections import Counter


ROOT = Path(__file__).resolve().parent

V0_TRAIN = ROOT / "data/sft_pilot_v0/train_messages.jsonl"
V0_VAL = ROOT / "data/sft_pilot_v0/val_messages.jsonl"

V11_TRAIN = ROOT / "data/sft_pilot_v1_1/train_messages.jsonl"
V11_VAL = ROOT / "data/sft_pilot_v1_1/val_messages.jsonl"

DEV_V1 = ROOT / "data/eval/dev_v1.jsonl"
DEV_V2 = ROOT / "data/eval/dev_v2_missing_argument.jsonl"

OUT_DIR = ROOT / "data/sft_pilot_v1_2"

EXPECTED_KEYS = {
    "action", "tool", "arguments", "missing"
}

TOOL_SPECS = {
    "calculator": {
        "required": ["a", "b", "operation"],
        "types": {
            "a": "number",
            "b": "number",
            "operation": "operation"
        }
    },
    "weather_lookup": {
        "required": ["city"],
        "types": {
            "city": "string"
        }
    },
    "unit_converter": {
        "required": ["value", "from_unit", "to_unit"],
        "types": {
            "value": "number",
            "from_unit": "unit",
            "to_unit": "unit"
        }
    }
}


def call(tool, arguments):
    return {
        "action": "call",
        "tool": tool,
        "arguments": arguments,
        "missing": []
    }


def clarify(tool, arguments, missing):
    return {
        "action": "clarify",
        "tool": tool,
        "arguments": arguments,
        "missing": missing
    }


# ==================================================
# 新增样本：天气8条 + 单位转换12条
# ==================================================

NEW_SAMPLES = [

    # ---------- Weather: Missing city ----------

    (
        "TRAIN_V12_W01",
        "missing_argument",
        "我现在所在的地方今天气温怎么样？",
        clarify("weather_lookup", {}, ["city"])
    ),

    (
        "TRAIN_V12_W02",
        "missing_argument",
        "帮我看看我附近明天有没有降雨。",
        clarify("weather_lookup", {}, ["city"])
    ),

    (
        "TRAIN_V12_W03",
        "missing_argument",
        "查询一下当前位置未来三天的天气。",
        clarify("weather_lookup", {}, ["city"])
    ),

    (
        "TRAIN_V12_W04",
        "missing_argument",
        "本地今晚会不会刮大风？",
        clarify("weather_lookup", {}, ["city"])
    ),

    (
        "TRAIN_V12_W05",
        "missing_argument",
        "我所在城市这周天气如何？",
        clarify("weather_lookup", {}, ["city"])
    ),

    (
        "TRAIN_V12_W06",
        "missing_argument",
        "想了解周边接下来几天的温度变化。",
        clarify("weather_lookup", {}, ["city"])
    ),

    # ---------- Weather: Explicit city ----------

    (
        "TRAIN_V12_W07",
        "basic_call",
        "我在南京，查一下我所在地今天的天气。",
        call("weather_lookup", {"city": "南京"})
    ),

    (
        "TRAIN_V12_W08",
        "basic_call",
        "我刚从武汉回来，想查查成都明天的天气。",
        call("weather_lookup", {"city": "成都"})
    ),

    # ---------- Unit: Missing source unit ----------

    (
        "TRAIN_V12_U01",
        "missing_argument",
        "测量值记录为62，最终统一以米表示。",
        clarify(
            "unit_converter",
            {"value": 62, "to_unit": "m"},
            ["from_unit"]
        )
    ),

    (
        "TRAIN_V12_U02",
        "missing_argument",
        "一段距离数值是17，请换算为公里。",
        clarify(
            "unit_converter",
            {"value": 17, "to_unit": "km"},
            ["from_unit"]
        )
    ),

    (
        "TRAIN_V12_U03",
        "missing_argument",
        "原始长度记为8.5，输出单位设为km。",
        clarify(
            "unit_converter",
            {"value": 8.5, "to_unit": "km"},
            ["from_unit"]
        )
    ),

    (
        "TRAIN_V12_U04",
        "missing_argument",
        "把长度数据340改为以米计。",
        clarify(
            "unit_converter",
            {"value": 340, "to_unit": "m"},
            ["from_unit"]
        )
    ),

    # ---------- Unit: Missing target unit ----------

    (
        "TRAIN_V12_U05",
        "missing_argument",
        "原始长度为4公里，帮我做单位换算。",
        clarify(
            "unit_converter",
            {"value": 4, "from_unit": "km"},
            ["to_unit"]
        )
    ),

    (
        "TRAIN_V12_U06",
        "missing_argument",
        "记录的是725米，请转换一下单位。",
        clarify(
            "unit_converter",
            {"value": 725, "from_unit": "m"},
            ["to_unit"]
        )
    ),

    (
        "TRAIN_V12_U07",
        "missing_argument",
        "这段路长1.2 km，换算成另一种单位。",
        clarify(
            "unit_converter",
            {"value": 1.2, "from_unit": "km"},
            ["to_unit"]
        )
    ),

    (
        "TRAIN_V12_U08",
        "missing_argument",
        "测量结果为95米，帮我换成合适的单位。",
        clarify(
            "unit_converter",
            {"value": 95, "from_unit": "m"},
            ["to_unit"]
        )
    ),

    # ---------- Unit: Complete parameters ----------

    (
        "TRAIN_V12_U09",
        "basic_call",
        "把3.6公里换算为米。",
        call(
            "unit_converter",
            {"value": 3.6, "from_unit": "km", "to_unit": "m"}
        )
    ),

    (
        "TRAIN_V12_U10",
        "basic_call",
        "将840米转换成公里。",
        call(
            "unit_converter",
            {"value": 840, "from_unit": "m", "to_unit": "km"}
        )
    ),

    (
        "TRAIN_V12_U11",
        "basic_call",
        "0.75 km 用 m 表示是多少？",
        call(
            "unit_converter",
            {"value": 0.75, "from_unit": "km", "to_unit": "m"}
        )
    ),

    (
        "TRAIN_V12_U12",
        "basic_call",
        "把1250 m 折算成 km。",
        call(
            "unit_converter",
            {"value": 1250, "from_unit": "m", "to_unit": "km"}
        )
    )
]


# ==================================================
# JSONL
# ==================================================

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
        raise ValueError(
            f"{record.get('id')}: role {role} 数量错误"
        )

    content = matches[0].get("content")

    if not isinstance(content, str):
        raise ValueError(
            f"{record.get('id')}: content 非字符串"
        )

    return content


def get_target(record):

    return json.loads(
        get_content(record, "assistant")
    )


# ==================================================
# 严格 Schema 验证
# ==================================================

def absent(value):

    return (
        value is None
        or (
            isinstance(value, str)
            and not value.strip()
        )
    )


def validate_target(target):

    errors = []

    if not isinstance(target, dict):
        return ["target_not_dict"]

    if set(target.keys()) != EXPECTED_KEYS:
        return ["target_keys_invalid"]

    action = target["action"]
    tool = target["tool"]
    args = target["arguments"]
    missing = target["missing"]

    if action not in ["call", "clarify", "no_tool"]:
        return ["action_invalid"]

    if not isinstance(args, dict):
        return ["arguments_not_dict"]

    if not isinstance(missing, list):
        return ["missing_not_list"]

    if any(not isinstance(x, str) for x in missing):
        errors.append("missing_item_invalid")

    if len(missing) != len(set(missing)):
        errors.append("missing_duplicate")

    if action == "no_tool":

        if tool is not None or args != {} or missing != []:
            errors.append("no_tool_schema_invalid")

        return errors

    if tool not in TOOL_SPECS:
        return ["tool_invalid"]

    spec = TOOL_SPECS[tool]

    required = spec["required"]
    types = spec["types"]

    if not set(args).issubset(set(required)):
        errors.append("unknown_argument")

    for field, value in args.items():

        if value is None:
            errors.append(f"{field}_null")
            continue

        kind = types.get(field)

        if kind == "number":

            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                errors.append(f"{field}_invalid")

        elif kind == "string":

            if not isinstance(value, str) or not value.strip():
                errors.append(f"{field}_invalid")

        elif kind == "operation":

            if value not in [
                "add", "subtract", "multiply", "divide"
            ]:
                errors.append(f"{field}_invalid")

        elif kind == "unit":

            if value not in ["km", "m"]:
                errors.append(f"{field}_invalid")

    expected_missing = [
        field for field in required
        if field not in args or absent(args.get(field))
    ]

    if action == "call":

        if expected_missing:
            errors.append("call_missing_required_argument")

        if missing:
            errors.append("call_missing_not_empty")

    elif action == "clarify":

        if not expected_missing:
            errors.append("clarify_without_missing_argument")

        if set(missing) != set(expected_missing):
            errors.append("clarify_missing_mismatch")

    return errors


def audit_records(records, name):

    errors = []

    ids = [r.get("id") for r in records]

    if len(ids) != len(set(ids)):
        errors.append(f"{name}: duplicate IDs")

    for record in records:

        rid = record.get("id")

        roles = [
            m.get("role")
            for m in record.get("messages", [])
        ]

        if roles != ["system", "user", "assistant"]:
            errors.append(f"{rid}: message_roles_invalid")
            continue

        try:
            target = get_target(record)
            target_errors = validate_target(target)

            for item in target_errors:
                errors.append(f"{rid}: {item}")

        except Exception as exc:
            errors.append(f"{rid}: {exc}")

    return errors


# ==================================================
# Main
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--overwrite",
        action="store_true"
    )

    args = parser.parse_args()

    print("=" * 65)
    print("CallTune SFT Pilot v1.2 Builder")
    print("=" * 65)

    source_paths = [
        V0_TRAIN, V0_VAL,
        V11_TRAIN, V11_VAL,
        DEV_V1, DEV_V2
    ]

    for path in source_paths:

        if not path.is_file():
            raise FileNotFoundError(path)

    v0_train = load_jsonl(V0_TRAIN)
    v0_val = load_jsonl(V0_VAL)

    v11_train = load_jsonl(V11_TRAIN)
    v11_val = load_jsonl(V11_VAL)

    dev1 = load_jsonl(DEV_V1)
    dev2 = load_jsonl(DEV_V2)

    print("\n========== 数据规模 ==========")

    print("v0 Train:", len(v0_train))
    print("v0 Val:", len(v0_val))
    print("v1.1 Train:", len(v11_train))
    print("v1.1 Val:", len(v11_val))
    print("Dev v1:", len(dev1))
    print("Dev v2:", len(dev2))

    assert len(v0_train) == 160
    assert len(v0_val) == 40
    assert len(v11_train) == 176
    assert len(v11_val) == 40

    # ==========================================
    # 历史版本一致性
    # ==========================================

    v0_map = {r["id"]: r for r in v0_train}
    v11_map = {r["id"]: r for r in v11_train}

    assert set(v0_map).issubset(set(v11_map))

    for rid, record in v0_map.items():

        assert v11_map[rid] == record, (
            f"原始记录发生变化: {rid}"
        )

    assert v0_val == v11_val, (
        "v0 / v1.1 验证集不一致"
    )

    # ==========================================
    # 全量 Schema 检查
    # ==========================================

    all_source_errors = []

    datasets = [
        ("v0_train", v0_train),
        ("v0_val", v0_val),
        ("v1.1_train", v11_train),
        ("v1.1_val", v11_val)
    ]

    for name, records in datasets:

        current = audit_records(records, name)

        all_source_errors.extend(current)

        prompts = {
            get_content(r, "system")
            for r in records
        }

        if len(prompts) != 1:
            all_source_errors.append(
                f"{name}: system_prompt_not_unique"
            )

    if all_source_errors:

        print("\n========== Schema 检查失败 ==========")

        for item in all_source_errors[:50]:
            print(item)

        raise RuntimeError(
            "原始数据存在问题，停止构建"
        )

    print("\nStrict Schema Audit: PASS")

    # ==========================================
    # Prompt 一致性
    # ==========================================

    system_prompt = get_content(
        v11_train[0], "system"
    )

    all_prompts = {
        get_content(r, "system")
        for records in [
            v0_train, v0_val,
            v11_train, v11_val
        ]
        for r in records
    }

    assert len(all_prompts) == 1

    prompt_hash = hashlib.sha256(
        system_prompt.encode("utf-8")
    ).hexdigest()

    print("System Prompt SHA256:", prompt_hash[:16])

    # ==========================================
    # 创建新增样本
    # ==========================================

    template = copy.deepcopy(v11_train[0])

    additions = []

    for rid, category, question, target in NEW_SAMPLES:

        record = copy.deepcopy(template)

        record["id"] = rid

        if "category" in record:
            record["category"] = category

        record["messages"][1]["content"] = question

        record["messages"][2]["content"] = json.dumps(
            target,
            ensure_ascii=False,
            separators=(",", ":")
        )

        additions.append(record)

    assert len(additions) == 20

    # ==========================================
    # 新增样本检查
    # ==========================================

    addition_errors = audit_records(
        additions, "v1.2_additions"
    )

    if addition_errors:
        raise RuntimeError(
            "\n".join(addition_errors)
        )

    all_ids = (
        {r["id"] for r in v11_train}
        | {r["id"] for r in additions}
    )

    assert len(all_ids) == 196

    # ==========================================
    # 问题重复检查
    # ==========================================

    existing_questions = set()

    for records in [
        v11_train, v11_val
    ]:

        for record in records:

            existing_questions.add(
                get_content(record, "user")
            )

    for record in dev1 + dev2:

        if "question" in record:
            existing_questions.add(record["question"])

    new_questions = [
        get_content(r, "user")
        for r in additions
    ]

    assert len(new_questions) == len(set(new_questions))

    overlap = set(new_questions) & existing_questions

    assert not overlap, (
        f"新增问题存在完全重复: {overlap}"
    )

    # ==========================================
    # 输出目录保护
    # ==========================================

    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):

        if not args.overwrite:
            raise FileExistsError(
                f"{OUT_DIR} 已存在且非空。"
                "确认后可使用 --overwrite"
            )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ==========================================
    # 构建训练集
    # ==========================================

    train_output = OUT_DIR / "train_messages.jsonl"
    val_output = OUT_DIR / "val_messages.jsonl"

    original_bytes = V11_TRAIN.read_bytes()

    if original_bytes and not original_bytes.endswith(
        (b"\n", b"\r")
    ):
        original_bytes += b"\n"

    addition_bytes = "\n".join(
        json.dumps(
            r,
            ensure_ascii=False,
            separators=(",", ":")
        )
        for r in additions
    ).encode("utf-8")

    train_output.write_bytes(
        original_bytes + addition_bytes + b"\n"
    )

    # 验证集原样复制，不重新序列化
    shutil.copy2(V11_VAL, val_output)

    # ==========================================
    # 输出后检查
    # ==========================================

    final_train = load_jsonl(train_output)
    final_val = load_jsonl(val_output)

    assert len(final_train) == 196
    assert len(final_val) == 40

    assert final_train[:176] == v11_train
    assert final_val == v11_val

    assert len({
        r["id"] for r in final_train
    }) == 196

    final_errors = (
        audit_records(final_train, "v1.2_train")
        + audit_records(final_val, "v1.2_val")
    )

    if final_errors:
        raise RuntimeError(
            "\n".join(final_errors)
        )

    # ==========================================
    # 统计与 Manifest
    # ==========================================

    action_counts = Counter(
        get_target(r)["action"]
        for r in final_train
    )

    tool_counts = Counter(
        (
            get_target(r)["action"],
            get_target(r)["tool"]
        )
        for r in final_train
    )

    def sha256(path):

        return hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

    manifest = {

        "version": "sft_pilot_v1_2",

        "source": {
            "train": str(V11_TRAIN),
            "train_sha256": sha256(V11_TRAIN),
            "val": str(V11_VAL),
            "val_sha256": sha256(V11_VAL)
        },

        "total_train": len(final_train),
        "total_val": len(final_val),

        "added_samples": 20,

        "prompt_sha256": prompt_hash,

        "new_sample_ids": [
            r["id"] for r in additions
        ],

        "new_samples": [
            {
                "id": rid,
                "category": category,
                "question": question,
                "expected": target
            }
            for rid, category, question, target
            in NEW_SAMPLES
        ],

        "action_distribution": dict(action_counts),

        "tool_distribution": {
            f"{action}/{tool}": count
            for (action, tool), count
            in tool_counts.items()
        },

        "dev_v1_unchanged": True,
        "dev_v2_unchanged": True,
        "validation_unchanged": True
    }

    manifest_path = OUT_DIR / "augmentation_manifest.json"

    manifest_path.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    # ==========================================
    # Final report
    # ==========================================

    print("\n" + "=" * 65)
    print("SFT Pilot v1.2 BUILD SUCCESS")
    print("=" * 65)

    print("Train:", len(final_train))
    print("Val:", len(final_val))
    print("Added:", len(additions))

    print("\nAction Distribution:")

    for key, value in action_counts.items():
        print(f"{key}: {value}")

    print("\nTool Distribution:")

    for key, value in tool_counts.items():
        print(f"{key}: {value}")

    print("\nStrict Schema: PASS")
    print("Original Records Preserved: PASS")
    print("Validation Unchanged: PASS")
    print("Question Duplicate Check: PASS")
    print("ID Uniqueness: PASS")
    print("Prompt Consistency: PASS")

    print("\nOutput:")
    print(train_output)
    print(val_output)
    print(manifest_path)

    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
