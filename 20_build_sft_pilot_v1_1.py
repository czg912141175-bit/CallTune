
import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent

BASE_DIR = ROOT / "data" / "sft_pilot_v0"
OUT_DIR = ROOT / "data" / "sft_pilot_v1_1"

TOOLS_FILE = ROOT / "data" / "tools_v1.json"
EVAL_V1 = ROOT / "data" / "eval" / "dev_v1.jsonl"
EVAL_V2 = ROOT / "data" / "eval" / "dev_v2_missing_argument.jsonl"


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


# ==========================================
# 1. 新增训练样本：16条
# ==========================================

SFT_ADDITIONS = [
    # Weather: 6 clarify + 2 call

    ("TRAIN_V11_W01", "missing_argument",
     "我想安排一次户外活动，先帮我了解气象条件。",
     clarify("weather_lookup", {}, ["city"])),

    ("TRAIN_V11_W02", "missing_argument",
     "接下来几天是否适合晾晒？",
     clarify("weather_lookup", {}, ["city"])),

    ("TRAIN_V11_W03", "missing_argument",
     "晚间出行前，帮我确认风雨情况。",
     clarify("weather_lookup", {}, ["city"])),

    ("TRAIN_V11_W04", "missing_argument",
     "想了解周边气温变化趋势。",
     clarify("weather_lookup", {}, ["city"])),

    ("TRAIN_V11_W05", "missing_argument",
     "能否查看未来一段时间的降水概率？",
     clarify("weather_lookup", {}, ["city"])),

    ("TRAIN_V11_W06", "missing_argument",
     "请告诉我这两天冷不冷。",
     clarify("weather_lookup", {}, ["city"])),

    ("TRAIN_V11_W07", "basic_call",
     "帮我查一下合肥今天的天气。",
     call("weather_lookup", {"city": "合肥"})),

    ("TRAIN_V11_W08", "basic_call",
     "看看珠海明天会不会下雨。",
     call("weather_lookup", {"city": "珠海"})),

    # Unit Converter: 6 clarify + 2 call

    ("TRAIN_V11_U01", "missing_argument",
     "测量表中记录的长度数值为875，最终需要以米为单位保存。",
     clarify("unit_converter",
             {"value": 875, "to_unit": "m"},
             ["from_unit"])),

    ("TRAIN_V11_U02", "missing_argument",
     "有一段73的长度数据，麻烦换算成米。",
     clarify("unit_converter",
             {"value": 73, "to_unit": "m"},
             ["from_unit"])),

    ("TRAIN_V11_U03", "missing_argument",
     "这个长度是48，换算成公里。",
     clarify("unit_converter",
             {"value": 48, "to_unit": "km"},
             ["from_unit"])),

    ("TRAIN_V11_U04", "missing_argument",
     "把12千米转换一下。",
     clarify("unit_converter",
             {"value": 12, "from_unit": "km"},
             ["to_unit"])),

    ("TRAIN_V11_U05", "missing_argument",
     "420米折算一下，最终单位还没定。",
     clarify("unit_converter",
             {"value": 420, "from_unit": "m"},
             ["to_unit"])),

    ("TRAIN_V11_U06", "missing_argument",
     "我测得长度为6.5公里，想做单位转换。",
     clarify("unit_converter",
             {"value": 6.5, "from_unit": "km"},
             ["to_unit"])),

    ("TRAIN_V11_U07", "basic_call",
     "把7.2公里转换成米。",
     call("unit_converter",
          {"value": 7.2, "from_unit": "km", "to_unit": "m"})),

    ("TRAIN_V11_U08", "basic_call",
     "将950米折算为公里。",
     call("unit_converter",
          {"value": 950, "from_unit": "m", "to_unit": "km"}))
]


# ==========================================
# 2. 独立困难测试集：12条
# 不参与训练
# ==========================================

CHALLENGE = [
    # Weather: 4 clarify + 2 call

    ("DEV_V2_W01", "missing_argument",
     "出门前想确认一下会不会有雨。",
     clarify("weather_lookup", {}, ["city"])),

    ("DEV_V2_W02", "missing_argument",
     "能查查目的地接下来几天的气候吗？",
     clarify("weather_lookup", {}, ["city"])),

    ("DEV_V2_W03", "missing_argument",
     "我需要了解附近的温度情况。",
     clarify("weather_lookup", {}, ["city"])),

    ("DEV_V2_W04", "missing_argument",
     "请帮我查一下我目前所在地的天气情况。",
     clarify("weather_lookup", {}, ["city"])),

    ("DEV_V2_W05", "basic_call",
     "查一下兰州今天的天气。",
     call("weather_lookup", {"city": "兰州"})),

    ("DEV_V2_W06", "basic_call",
     "帮我看看无锡明天的降雨情况。",
     call("weather_lookup", {"city": "无锡"})),

    # Unit Converter: 4 clarify + 2 call

    ("DEV_V2_U01", "missing_argument",
     "这段测量数据记作62，最终希望以米为单位。",
     clarify("unit_converter",
             {"value": 62, "to_unit": "m"},
             ["from_unit"])),

    ("DEV_V2_U02", "missing_argument",
     "把编号对应的长度17统一换算成公里。",
     clarify("unit_converter",
             {"value": 17, "to_unit": "km"},
             ["from_unit"])),

    ("DEV_V2_U03", "missing_argument",
     "8公里的路程，给我改成另一种单位表示。",
     clarify("unit_converter",
             {"value": 8, "from_unit": "km"},
             ["to_unit"])),

    ("DEV_V2_U04", "missing_argument",
     "现场记录为340米，帮我换算后再告诉我。",
     clarify("unit_converter",
             {"value": 340, "from_unit": "m"},
             ["to_unit"])),

    ("DEV_V2_U05", "basic_call",
     "2.4 km 用米表示是多少？",
     call("unit_converter",
          {"value": 2.4, "from_unit": "km", "to_unit": "m"})),

    ("DEV_V2_U06", "basic_call",
     "把630米折成公里给我。",
     call("unit_converter",
          {"value": 630, "from_unit": "m", "to_unit": "km"}))
]


# ==========================================
# 3. 基础工具函数
# ==========================================

def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


def write_jsonl(path, records):
    with path.open(
        "w",
        encoding="utf-8",
        newline="\n"
    ) as f:
        for record in records:
            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    separators=(",", ":")
                ) + "\n"
            )


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def normalize(text):
    return " ".join(text.casefold().split())


# ==========================================
# 4. Schema 检查
# ==========================================

def validate_target(target, tool_map):

    assert set(target.keys()) == {
        "action", "tool", "arguments", "missing"
    }

    action = target["action"]
    tool = target["tool"]
    arguments = target["arguments"]
    missing = target["missing"]

    assert isinstance(arguments, dict)
    assert isinstance(missing, list)

    if action == "no_tool":
        assert tool is None
        assert arguments == {}
        assert missing == []
        return

    assert action in ("call", "clarify")
    assert tool in tool_map

    spec = tool_map[tool]["parameters"]
    properties = spec["properties"]
    required = spec["required"]

    assert set(arguments).issubset(properties)

    expected_missing = [
        key for key in required
        if key not in arguments
    ]

    assert missing == expected_missing, (
        f"Missing字段错误: {target}"
    )

    if action == "call":
        assert len(missing) == 0

    if action == "clarify":
        assert len(missing) > 0

    for key, value in arguments.items():

        prop = properties[key]
        expected_type = prop["type"]

        if expected_type == "number":
            assert isinstance(value, (int, float))
            assert not isinstance(value, bool)

        elif expected_type == "string":
            assert isinstance(value, str)

        if "enum" in prop:
            assert value in prop["enum"]


# ==========================================
# 5. 数据构建
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--overwrite",
        action="store_true"
    )

    args = parser.parse_args()

    print("=" * 60)
    print("CallTune SFT Pilot v1.1 数据构建")
    print("=" * 60)

    # 检查输入文件

    for path in [
        BASE_DIR / "train_messages.jsonl",
        BASE_DIR / "val_messages.jsonl",
        TOOLS_FILE,
        EVAL_V1
    ]:
        assert path.is_file(), f"文件不存在: {path}"

    train_path = BASE_DIR / "train_messages.jsonl"
    val_path = BASE_DIR / "val_messages.jsonl"

    original_train_bytes = train_path.read_bytes()
    original_val_bytes = val_path.read_bytes()
    original_eval_bytes = EVAL_V1.read_bytes()

    train = read_jsonl(train_path)
    val = read_jsonl(val_path)
    eval_v1 = read_jsonl(EVAL_V1)

    assert len(train) == 160
    assert len(val) == 40

    print("原始Train:", len(train))
    print("原始Val:", len(val))
    print("现有Dev:", len(eval_v1))

    # System Prompt 一致性

    prompts = {
        item["messages"][0]["content"]
        for item in train + val
    }

    assert len(prompts) == 1, (
        "Train/Val System Prompt 不一致"
    )

    system_prompt = next(iter(prompts))

    assert all(
        [m["role"] for m in item["messages"]]
        == ["system", "user", "assistant"]
        for item in train + val
    )

    print("System Prompt 一致: PASS")

    # 读取工具 Schema

    tools = json.loads(
        TOOLS_FILE.read_text(encoding="utf-8")
    )

    tool_map = {
        item["name"]: item
        for item in tools
    }

    # 新增数据检查

    existing_ids = {
        item["id"] for item in train + val
    }

    new_ids = [item[0] for item in SFT_ADDITIONS]

    assert len(new_ids) == len(set(new_ids))
    assert not existing_ids.intersection(new_ids)

    new_questions = [
        normalize(item[2])
        for item in SFT_ADDITIONS
    ]

    assert len(new_questions) == len(set(new_questions))

    existing_questions = {
        normalize(item["messages"][1]["content"])
        for item in train + val
    }

    eval_questions = {
        normalize(item["question"])
        for item in eval_v1
    }

    assert not set(new_questions).intersection(
        existing_questions | eval_questions
    ), "新增训练样本与现有数据存在完全重复的问题"

    # 构造训练记录

    new_records = []

    for sample_id, category, question, target in SFT_ADDITIONS:

        validate_target(target, tool_map)

        record = {
            "id": sample_id,
            "category": category,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": question
                },
                {
                    "role": "assistant",
                    "content": json.dumps(
                        target,
                        ensure_ascii=False,
                        separators=(",", ":")
                    )
                }
            ]
        }

        new_records.append(record)

    final_train = train + new_records

    assert len(final_train) == 176

    # 构造独立困难测试集

    challenge_records = []

    for sample_id, category, question, target in CHALLENGE:

        validate_target(target, tool_map)

        challenge_records.append({
            "id": sample_id,
            "category": category,
            "question": question,
            "expected": target
        })

    assert len(challenge_records) == 12

    challenge_ids = [
        item["id"] for item in challenge_records
    ]

    assert len(challenge_ids) == len(set(challenge_ids))

    challenge_questions = {
        normalize(item["question"])
        for item in challenge_records
    }

    assert len(challenge_questions) == 12

    assert not challenge_questions.intersection(
        existing_questions
        | set(new_questions)
        | eval_questions
    ), "困难测试集与训练集或现有Dev存在完全重复的问题"

    # ==========================================
    # 6. 写入前检查
    # ==========================================

    print("\n========== 数据统计 ==========")

    action_stats = Counter()
    tool_stats = Counter()

    for item in final_train:

        target = json.loads(
            item["messages"][2]["content"]
        )

        action_stats[target["action"]] += 1

        tool_stats[
            (target["action"], target["tool"])
        ] += 1

    print("最终Train:", len(final_train))
    print("新增样本:", len(new_records))
    print("Val:", len(val))
    print("新困难测试集:", len(challenge_records))

    print("\n动作分布:")

    for key, count in sorted(action_stats.items()):
        print(f"{key}: {count}")

    print("\n工具分布:")

    for key, count in sorted(tool_stats.items()):
        print(f"{key}: {count}")

    # ==========================================
    # 7. 输出文件
    # ==========================================

    if (
        (OUT_DIR.exists() and any(OUT_DIR.iterdir()))
        or EVAL_V2.exists()
    ):

        if not args.overwrite:
            raise FileExistsError(
                "目标文件已经存在。"
                "如确认覆盖，请使用 --overwrite"
            )

        if OUT_DIR.exists():
            shutil.rmtree(OUT_DIR)

        if EVAL_V2.exists():
            EVAL_V2.unlink()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    write_jsonl(
        OUT_DIR / "train_messages.jsonl",
        final_train
    )

    # 原样复制原始验证集

    (OUT_DIR / "val_messages.jsonl").write_bytes(
        original_val_bytes
    )

    # 独立困难测试集

    write_jsonl(
        EVAL_V2,
        challenge_records
    )

    # 数据增强清单

    manifest = {
        "version": "sft_pilot_v1_1",
        "base_dataset": "sft_pilot_v0",
        "base_train_count": len(train),
        "added_train_count": len(new_records),
        "final_train_count": len(final_train),
        "validation_count": len(val),
        "challenge_count": len(challenge_records),
        "validation_unchanged": True,
        "dev_v1_unchanged": True,
        "base_train_sha256": sha256(original_train_bytes),
        "base_val_sha256": sha256(original_val_bytes),
        "dev_v1_sha256": sha256(original_eval_bytes),
        "added_samples": [
            {
                "id": x[0],
                "category": x[1],
                "question": x[2],
                "expected": x[3]
            }
            for x in SFT_ADDITIONS
        ],
        "challenge_samples": [
            {
                "id": x["id"],
                "category": x["category"],
                "question": x["question"]
            }
            for x in challenge_records
        ]
    }

    (OUT_DIR / "augmentation_manifest.json").write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2
        ) + "\n",
        encoding="utf-8"
    )

    # ==========================================
    # 8. 最终完整性检查
    # ==========================================

    check_train = read_jsonl(
        OUT_DIR / "train_messages.jsonl"
    )

    check_val = read_jsonl(
        OUT_DIR / "val_messages.jsonl"
    )

    check_eval = read_jsonl(EVAL_V2)

    assert len(check_train) == 176
    assert len(check_val) == 40
    assert len(check_eval) == 12

    assert (
        sha256(
            (OUT_DIR / "val_messages.jsonl").read_bytes()
        )
        == sha256(original_val_bytes)
    )

    assert sha256(EVAL_V1.read_bytes()) == sha256(
        original_eval_bytes
    )

    print("\n" + "=" * 60)
    print("SFT Pilot v1.1 数据构建成功")
    print("=" * 60)

    print("Train:", OUT_DIR / "train_messages.jsonl")
    print("Val:", OUT_DIR / "val_messages.jsonl")
    print("Manifest:", OUT_DIR / "augmentation_manifest.json")
    print("困难测试集:", EVAL_V2)

    print("\nTrain: 160 -> 176")
    print("Val: 40 -> 40（完全不变）")
    print("Dev v1: 未修改")
    print("Dev v2: 12条")
    print("Schema 检查: PASS")
    print("数据隔离检查: PASS")
    print("完整性检查: PASS")

    print("\n下一步：检查数据，通过后再开始 QLoRA v2 训练。")


if __name__ == "__main__":
    main()
