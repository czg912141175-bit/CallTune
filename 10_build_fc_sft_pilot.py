
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOOLS_PATH = ROOT / "data" / "tools_v1.json"
DEV_PATH = ROOT / "data" / "eval" / "dev_v1.jsonl"
OUTPUT_DIR = ROOT / "data" / "sft_pilot_v0"

SEED = 20261110
RNG = random.Random(SEED)

COUNTS = {
    "train": {
        "basic_call": 64,
        "distractor_call": 40,
        "missing_argument": 40,
        "unsupported_tool": 16,
    },
    "val": {
        "basic_call": 16,
        "distractor_call": 10,
        "missing_argument": 10,
        "unsupported_tool": 4,
    },
}

CITIES = [
    "南京", "武汉", "苏州", "杭州",
    "天津", "昆明", "青岛", "厦门",
    "合肥", "长沙", "宁波", "大连",
    "郑州", "福州", "哈尔滨", "济南"
]

PERIODS = [
    "今天", "明天", "后天", "周一",
    "周二", "周三", "周五", "周末",
    "今晚", "明早", "下周一", "周六"
]


# =====================================
# 1. 标准标签
# =====================================

def call(tool, args):
    return {
        "action": "call",
        "tool": tool,
        "arguments": args,
        "missing": []
    }


def clarify(tool, args, missing):
    return {
        "action": "clarify",
        "tool": tool,
        "arguments": args,
        "missing": missing
    }


def no_tool():
    return {
        "action": "no_tool",
        "tool": None,
        "arguments": {},
        "missing": []
    }


# =====================================
# 2. 生成单条样本
# =====================================

def make_case(split, category, index):

    a = RNG.randint(2, 199)
    b = RNG.randint(2, 99)
    value = RNG.randint(2, 900)

    city, other_city = RNG.sample(CITIES, 2)
    period = RNG.choice(PERIODS)
    hour = RNG.randint(6, 22)

    if category == "basic_call":

        if split == "train":
            cases = [
                (
                    f"请计算{a}加上{b}。",
                    call("calculator", {
                        "a": a, "b": b,
                        "operation": "add"
                    })
                ),
                (
                    f"求{a}减去{b}的结果。",
                    call("calculator", {
                        "a": a, "b": b,
                        "operation": "subtract"
                    })
                ),
                (
                    f"{a}与{b}相乘是多少？",
                    call("calculator", {
                        "a": a, "b": b,
                        "operation": "multiply"
                    })
                ),
                (
                    f"{a}除以{b}，帮我计算一下。",
                    call("calculator", {
                        "a": a, "b": b,
                        "operation": "divide"
                    })
                ),
                (
                    f"麻烦查询一下{city}的天气。",
                    call("weather_lookup", {
                        "city": city
                    })
                ),
                (
                    f"我需要知道{city}当前的天气情况。",
                    call("weather_lookup", {
                        "city": city
                    })
                ),
                (
                    f"把{value}公里换为米。",
                    call("unit_converter", {
                        "value": value,
                        "from_unit": "km",
                        "to_unit": "m"
                    })
                ),
                (
                    f"将{value}米折合为公里。",
                    call("unit_converter", {
                        "value": value,
                        "from_unit": "m",
                        "to_unit": "km"
                    })
                ),
            ]

        else:
            cases = [
                (
                    f"两数相加：{a}和{b}。",
                    call("calculator", {
                        "a": a, "b": b,
                        "operation": "add"
                    })
                ),
                (
                    f"算一算{a}扣除{b}之后是多少。",
                    call("calculator", {
                        "a": a, "b": b,
                        "operation": "subtract"
                    })
                ),
                (
                    f"求{a}和{b}的乘积。",
                    call("calculator", {
                        "a": a, "b": b,
                        "operation": "multiply"
                    })
                ),
                (
                    f"计算{a}与{b}的商。",
                    call("calculator", {
                        "a": a, "b": b,
                        "operation": "divide"
                    })
                ),
                (
                    f"准备前往{city}，请查当地天气。",
                    call("weather_lookup", {
                        "city": city
                    })
                ),
                (
                    f"请将{value}km换算成m。",
                    call("unit_converter", {
                        "value": value,
                        "from_unit": "km",
                        "to_unit": "m"
                    })
                ),
                (
                    f"{value}m折算为km是多少？",
                    call("unit_converter", {
                        "value": value,
                        "from_unit": "m",
                        "to_unit": "km"
                    })
                ),
            ]

    elif category == "distractor_call":

        if split == "train":
            cases = [
                (
                    f"我在{other_city}工作，想查的是{city}的天气。",
                    call("weather_lookup", {
                        "city": city
                    })
                ),
                (
                    f"刚从{other_city}回来，请帮我看看{city}天气。",
                    call("weather_lookup", {
                        "city": city
                    })
                ),
                (
                    f"别查询天气，直接计算{a}乘{b}。",
                    call("calculator", {
                        "a": a, "b": b,
                        "operation": "multiply"
                    })
                ),
                (
                    f"不是计算{a}加{b}，我要的是{a}减{b}。",
                    call("calculator", {
                        "a": a, "b": b,
                        "operation": "subtract"
                    })
                ),
                (
                    f"方向不要弄反：把{value}公里转换成米，不是米转公里。",
                    call("unit_converter", {
                        "value": value,
                        "from_unit": "km",
                        "to_unit": "m"
                    })
                ),
            ]

        else:
            cases = [
                (
                    f"虽然我住{other_city}，但这次要查{city}的天气。",
                    call("weather_lookup", {
                        "city": city
                    })
                ),
                (
                    f"请计算{a}与{b}的乘积，注意不是求和。",
                    call("calculator", {
                        "a": a, "b": b,
                        "operation": "multiply"
                    })
                ),
                (
                    f"更正换算方向：{value}米换成公里，而不是反过来。",
                    call("unit_converter", {
                        "value": value,
                        "from_unit": "m",
                        "to_unit": "km"
                    })
                ),
            ]

    elif category == "missing_argument":

        if split == "train":
            cases = [
                (
                    f"帮我看看{period}天气，不过还没确定查询哪座城市。",
                    clarify("weather_lookup", {}, ["city"])
                ),
                (
                    f"需要计算{a}乘以另一个尚未给出的数。",
                    clarify(
                        "calculator",
                        {"a": a, "operation": "multiply"},
                        ["b"]
                    )
                ),
                (
                    f"把{value}公里换成某个单位，目标单位我还没决定。",
                    clarify(
                        "unit_converter",
                        {"value": value, "from_unit": "km"},
                        ["to_unit"]
                    )
                ),
                (
                    f"把{value}转换成公里，但原始长度单位还不清楚。",
                    clarify(
                        "unit_converter",
                        {"value": value, "to_unit": "km"},
                        ["from_unit"]
                    )
                ),
                (
                    f"计算{a}减去另一个未知数。",
                    clarify(
                        "calculator",
                        {"a": a, "operation": "subtract"},
                        ["b"]
                    )
                ),
            ]

        else:
            cases = [
                (
                    f"{period}天气想查一下，具体城市暂未提供。",
                    clarify("weather_lookup", {}, ["city"])
                ),
                (
                    f"算{a}和一个待定数字的和。",
                    clarify(
                        "calculator",
                        {"a": a, "operation": "add"},
                        ["b"]
                    )
                ),
                (
                    f"有{value}米，转换后的单位以后再告诉你。",
                    clarify(
                        "unit_converter",
                        {"value": value, "from_unit": "m"},
                        ["to_unit"]
                    )
                ),
                (
                    f"数值是{value}，希望转换成米，原单位尚未知晓。",
                    clarify(
                        "unit_converter",
                        {"value": value, "to_unit": "m"},
                        ["from_unit"]
                    )
                ),
            ]

    elif category == "unsupported_tool":

        if split == "train":
            cases = [
                (
                    f"帮我设置{hour}点的起床闹铃。",
                    no_tool()
                ),
                (
                    f"替我向{city}的朋友发送短信。",
                    no_tool()
                ),
                (
                    f"帮我购买一张去{city}的火车票。",
                    no_tool()
                ),
                (
                    f"请在日历中安排{hour}点的视频会议。",
                    no_tool()
                ),
                (
                    f"播放一首适合{period}听的音乐。",
                    no_tool()
                ),
                (
                    f"给我的同事发送一封主题为{city}出差的邮件。",
                    no_tool()
                ),
            ]

        else:
            cases = [
                (
                    f"在手机上新建{hour}点的提醒事项。",
                    no_tool()
                ),
                (
                    f"帮我预订去{city}的机票。",
                    no_tool()
                ),
                (
                    f"给朋友发一条关于{city}旅行的微信消息。",
                    no_tool()
                ),
                (
                    f"为我预约{period}的理发。",
                    no_tool()
                ),
            ]

    else:
        raise ValueError(f"未知类别: {category}")

    choice = index % len(cases)
    question, expected = cases[choice]

    template_id = f"{split}:{category}:{choice}"

    return question, expected, template_id


# =====================================
# 3. 标签 Schema 校验
# =====================================

def validate_expected(expected, tools):

    assert isinstance(expected, dict)

    assert set(expected) == {
        "action", "tool", "arguments", "missing"
    }

    action = expected["action"]
    name = expected["tool"]
    args = expected["arguments"]
    missing = expected["missing"]

    assert isinstance(args, dict)
    assert isinstance(missing, list)
    assert all(isinstance(x, str) for x in missing)
    assert len(missing) == len(set(missing))

    if action == "no_tool":
        assert name is None
        assert args == {}
        assert missing == []
        return

    assert action in {"call", "clarify"}
    assert name in tools

    params = tools[name]["parameters"]
    props = params["properties"]
    required = set(params["required"])

    assert set(args).issubset(props)

    for key, val in args.items():

        spec = props[key]

        if spec["type"] == "number":
            assert type(val) in (int, float)

        elif spec["type"] == "string":
            assert isinstance(val, str)

        else:
            raise AssertionError("未支持的数据类型")

        if "enum" in spec:
            assert val in spec["enum"]

    missing_actual = required - set(args)

    if action == "call":
        assert not missing_actual
        assert missing == []

    else:
        assert missing_actual
        assert set(missing) == missing_actual


# =====================================
# 4. 文本归一化与去重
# =====================================

def normalize(text):
    text = unicodedata.normalize(
        "NFKC", text
    ).lower()

    return re.sub(r"[\W_]+", "", text)


# =====================================
# 5. 构建数据集
# =====================================

def main():

    assert TOOLS_PATH.is_file(), (
        f"缺少工具文件: {TOOLS_PATH}"
    )

    assert DEV_PATH.is_file(), (
        f"缺少开发评测集: {DEV_PATH}"
    )

    tools_list = json.loads(
        TOOLS_PATH.read_text(encoding="utf-8")
    )

    tools = {
        tool["name"]: tool
        for tool in tools_list
    }

    assert len(tools) == 3

    dev = [
        json.loads(line)
        for line in DEV_PATH.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    # Dev / Train / Val 共同去重
    seen = {
        normalize(item["question"])
        for item in dev
    }

    assert len(seen) == len(dev), (
        "Dev 集内部存在重复问题"
    )

    records_by_split = {}

    for split, counts in COUNTS.items():

        records = []

        for category, count in counts.items():

            for index in range(count):

                for _ in range(1000):

                    question, expected, template_id = (
                        make_case(
                            split, category, index
                        )
                    )

                    key = normalize(question)

                    if key not in seen:
                        break

                else:
                    raise RuntimeError(
                        f"无法生成唯一问题: "
                        f"{split}/{category}/{index}"
                    )

                validate_expected(
                    expected, tools
                )

                seen.add(key)

                records.append({
                    "id": (
                        f"{split.upper()}_"
                        f"{len(records) + 1:04d}"
                    ),
                    "category": category,
                    "template_id": template_id,
                    "question": question,
                    "expected": expected
                })

        assert len(records) == sum(
            counts.values()
        )

        RNG.shuffle(records)

        records_by_split[split] = records

    # 保存训练集和验证集
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for split, records in records_by_split.items():

        path = OUTPUT_DIR / f"{split}.jsonl"

        with path.open(
            "w",
            encoding="utf-8"
        ) as f:

            for record in records:
                f.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

        # 重新读取，检查写入完整性
        loaded = [
            json.loads(line)
            for line in path.read_text(
                encoding="utf-8"
            ).splitlines()
        ]

        assert loaded == records

        print(f"\n{split}: {len(records)} 条")
        print("保存位置:", path)

        print(
            "类别分布:",
            dict(Counter(
                r["category"]
                for r in records
            ))
        )

        print(
            "示例:",
            json.dumps(
                records[0],
                ensure_ascii=False
            )
        )

    train_questions = {
        r["question"]
        for r in records_by_split["train"]
    }

    val_questions = {
        r["question"]
        for r in records_by_split["val"]
    }

    assert not (
        train_questions & val_questions
    )

    print(
        "\n开发集、训练集、验证集"
        "问题去重检查通过。"
    )

    print("标签 Schema 校验通过。")
    print("SFT Pilot v0 数据构建完成！")


if __name__ == "__main__":
    main()
