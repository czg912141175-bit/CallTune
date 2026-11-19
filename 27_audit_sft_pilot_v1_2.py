import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent

V11_TRAIN = ROOT / "data/sft_pilot_v1_1/train_messages.jsonl"
V11_VAL = ROOT / "data/sft_pilot_v1_1/val_messages.jsonl"
V12_TRAIN = ROOT / "data/sft_pilot_v1_2/train_messages.jsonl"
V12_VAL = ROOT / "data/sft_pilot_v1_2/val_messages.jsonl"

DEV1 = ROOT / "data/eval/dev_v1.jsonl"
DEV2 = ROOT / "data/eval/dev_v2_missing_argument.jsonl"


def load(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def content(record, role):
    items = [
        m["content"]
        for m in record["messages"]
        if m["role"] == role
    ]
    assert len(items) == 1
    return items[0]


def target(record):
    return json.loads(content(record, "assistant"))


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


# 独立定义20条样本的预期结果
EXPECTED = {

    "TRAIN_V12_W01": (
        "我现在所在的地方今天气温怎么样？",
        clarify("weather_lookup", {}, ["city"])
    ),

    "TRAIN_V12_W02": (
        "帮我看看我附近明天有没有降雨。",
        clarify("weather_lookup", {}, ["city"])
    ),

    "TRAIN_V12_W03": (
        "查询一下当前位置未来三天的天气。",
        clarify("weather_lookup", {}, ["city"])
    ),

    "TRAIN_V12_W04": (
        "本地今晚会不会刮大风？",
        clarify("weather_lookup", {}, ["city"])
    ),

    "TRAIN_V12_W05": (
        "我所在城市这周天气如何？",
        clarify("weather_lookup", {}, ["city"])
    ),

    "TRAIN_V12_W06": (
        "想了解周边接下来几天的温度变化。",
        clarify("weather_lookup", {}, ["city"])
    ),

    "TRAIN_V12_W07": (
        "我在南京，查一下我所在地今天的天气。",
        call("weather_lookup", {"city": "南京"})
    ),

    "TRAIN_V12_W08": (
        "我刚从武汉回来，想查查成都明天的天气。",
        call("weather_lookup", {"city": "成都"})
    ),

    "TRAIN_V12_U01": (
        "测量值记录为62，最终统一以米表示。",
        clarify(
            "unit_converter",
            {"value": 62, "to_unit": "m"},
            ["from_unit"]
        )
    ),

    "TRAIN_V12_U02": (
        "一段距离数值是17，请换算为公里。",
        clarify(
            "unit_converter",
            {"value": 17, "to_unit": "km"},
            ["from_unit"]
        )
    ),

    "TRAIN_V12_U03": (
        "原始长度记为8.5，输出单位设为km。",
        clarify(
            "unit_converter",
            {"value": 8.5, "to_unit": "km"},
            ["from_unit"]
        )
    ),

    "TRAIN_V12_U04": (
        "把长度数据340改为以米计。",
        clarify(
            "unit_converter",
            {"value": 340, "to_unit": "m"},
            ["from_unit"]
        )
    ),

    "TRAIN_V12_U05": (
        "原始长度为4公里，帮我做单位换算。",
        clarify(
            "unit_converter",
            {"value": 4, "from_unit": "km"},
            ["to_unit"]
        )
    ),

    "TRAIN_V12_U06": (
        "记录的是725米，请转换一下单位。",
        clarify(
            "unit_converter",
            {"value": 725, "from_unit": "m"},
            ["to_unit"]
        )
    ),

    "TRAIN_V12_U07": (
        "这段路长1.2 km，换算成另一种单位。",
        clarify(
            "unit_converter",
            {"value": 1.2, "from_unit": "km"},
            ["to_unit"]
        )
    ),

    "TRAIN_V12_U08": (
        "测量结果为95米，帮我换成合适的单位。",
        clarify(
            "unit_converter",
            {"value": 95, "from_unit": "m"},
            ["to_unit"]
        )
    ),

    "TRAIN_V12_U09": (
        "把3.6公里换算为米。",
        call(
            "unit_converter",
            {"value": 3.6, "from_unit": "km", "to_unit": "m"}
        )
    ),

    "TRAIN_V12_U10": (
        "将840米转换成公里。",
        call(
            "unit_converter",
            {"value": 840, "from_unit": "m", "to_unit": "km"}
        )
    ),

    "TRAIN_V12_U11": (
        "0.75 km 用 m 表示是多少？",
        call(
            "unit_converter",
            {"value": 0.75, "from_unit": "km", "to_unit": "m"}
        )
    ),

    "TRAIN_V12_U12": (
        "把1250 m 折算成 km。",
        call(
            "unit_converter",
            {"value": 1250, "from_unit": "m", "to_unit": "km"}
        )
    )
}


def main():

    v11_train = load(V11_TRAIN)
    v11_val = load(V11_VAL)
    v12_train = load(V12_TRAIN)
    v12_val = load(V12_VAL)

    dev1 = load(DEV1)
    dev2 = load(DEV2)

    print("=" * 65)
    print("CallTune v1.2 Independent Semantic Audit")
    print("=" * 65)

    # 1. 数据规模
    assert len(v11_train) == 176
    assert len(v11_val) == 40
    assert len(v12_train) == 196
    assert len(v12_val) == 40

    print("\n[1] Dataset Size: PASS")

    # 2. 历史记录保护
    assert v12_train[:176] == v11_train
    assert v12_val == v11_val

    print("[2] Original Records Preservation: PASS")

    # 3. ID 唯一性
    train_ids = [r["id"] for r in v12_train]
    val_ids = [r["id"] for r in v12_val]
    dev1_ids = [r["id"] for r in dev1]
    dev2_ids = [r["id"] for r in dev2]

    assert len(train_ids) == len(set(train_ids))
    assert len(val_ids) == len(set(val_ids))
    assert len(dev1_ids) == len(set(dev1_ids))
    assert len(dev2_ids) == len(set(dev2_ids))

    assert not (set(train_ids) & set(val_ids))
    assert not (set(train_ids) & set(dev1_ids))
    assert not (set(train_ids) & set(dev2_ids))
    assert not (set(val_ids) & set(dev1_ids))
    assert not (set(val_ids) & set(dev2_ids))

    print("[3] Split ID Isolation: PASS")

    # 4. 新增样本逐条语义检查
    new_records = v12_train[176:]

    assert len(new_records) == 20

    actual_map = {
        r["id"]: r
        for r in new_records
    }

    assert set(actual_map) == set(EXPECTED)

    print("\n[4] Individual Semantic Audit")

    for rid, (expected_question, expected_target) in EXPECTED.items():

        record = actual_map[rid]

        actual_question = content(record, "user")
        actual_target = target(record)

        assert actual_question == expected_question, (
            f"{rid}: Question mismatch"
        )

        assert actual_target == expected_target, (
            f"{rid}: Target mismatch\n"
            f"Expected: {expected_target}\n"
            f"Actual: {actual_target}"
        )

        print(f"{rid}: PASS")

    # 5. 天气语义检查
    weather_ids = [
        rid for rid in EXPECTED
        if "_W" in rid
    ]

    weather_missing = [
        rid for rid in weather_ids
        if EXPECTED[rid][1]["action"] == "clarify"
    ]

    weather_calls = [
        rid for rid in weather_ids
        if EXPECTED[rid][1]["action"] == "call"
    ]

    assert len(weather_missing) == 6
    assert len(weather_calls) == 2

    assert EXPECTED["TRAIN_V12_W07"][1]["arguments"]["city"] == "南京"
    assert EXPECTED["TRAIN_V12_W08"][1]["arguments"]["city"] == "成都"

    print("\n[5] Weather Semantic Rules: PASS")

    # 6. 单位转换语义检查
    unit_ids = [
        rid for rid in EXPECTED
        if "_U" in rid
    ]

    missing_source = [
        rid for rid in unit_ids
        if EXPECTED[rid][1]["missing"] == ["from_unit"]
    ]

    missing_target = [
        rid for rid in unit_ids
        if EXPECTED[rid][1]["missing"] == ["to_unit"]
    ]

    complete = [
        rid for rid in unit_ids
        if EXPECTED[rid][1]["action"] == "call"
    ]

    assert len(missing_source) == 4
    assert len(missing_target) == 4
    assert len(complete) == 4

    for rid in missing_source:
        t = EXPECTED[rid][1]
        assert "value" in t["arguments"]
        assert "to_unit" in t["arguments"]
        assert "from_unit" not in t["arguments"]

    for rid in missing_target:
        t = EXPECTED[rid][1]
        assert "value" in t["arguments"]
        assert "from_unit" in t["arguments"]
        assert "to_unit" not in t["arguments"]

    print("[6] Unit Conversion Semantic Rules: PASS")

    # 7. 新增数据分布
    actions = Counter(
        target(r)["action"]
        for r in new_records
    )

    tools = Counter(
        (target(r)["action"], target(r)["tool"])
        for r in new_records
    )

    assert actions == Counter({
        "clarify": 14,
        "call": 6
    })

    assert tools == Counter({
        ("clarify", "weather_lookup"): 6,
        ("call", "weather_lookup"): 2,
        ("clarify", "unit_converter"): 8,
        ("call", "unit_converter"): 4
    })

    print("\n[7] New Sample Distribution: PASS")
    print("Actions:", dict(actions))
    print("Tools:", dict(tools))

    # 8. System Prompt 一致性
    prompts = {
        content(r, "system")
        for records in [v12_train, v12_val]
        for r in records
    }

    assert len(prompts) == 1

    print("[8] System Prompt Consistency: PASS")

    # 9. 新增问题与已有数据的完全重复检查
    old_questions = {
        content(r, "user")
        for records in [v11_train, v11_val]
        for r in records
    }

    old_questions.update(
        r["question"]
        for r in dev1 + dev2
        if "question" in r
    )

    new_questions = [
        content(r, "user")
        for r in new_records
    ]

    assert len(new_questions) == len(set(new_questions))
    assert not (set(new_questions) & old_questions)

    print("[9] Exact Question Duplication: PASS")

    print("\n" + "=" * 65)
    print("ALL INDEPENDENT AUDITS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()
