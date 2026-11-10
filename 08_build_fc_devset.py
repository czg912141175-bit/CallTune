
import json
import math
from collections import Counter
from pathlib import Path

# ==========================================
# 1. 路径配置
# ==========================================

ROOT = Path(__file__).resolve().parent
TOOLS_FILE = ROOT / "data" / "tools_v1.json"
DEV_FILE = ROOT / "data" / "eval" / "dev_v1.jsonl"

TOOLS_FILE.parent.mkdir(parents=True, exist_ok=True)
DEV_FILE.parent.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. 工具 Schema
# ==========================================

TOOLS = [
    {
        "name": "calculator",
        "description": "计算两个数字的加减乘除",
        "parameters": {
            "type": "object",
            "properties": {
                "a": {"type": "number"},
                "b": {"type": "number"},
                "operation": {
                    "type": "string",
                    "enum": [
                        "add",
                        "subtract",
                        "multiply",
                        "divide"
                    ]
                }
            },
            "required": ["a", "b", "operation"]
        }
    },
    {
        "name": "weather_lookup",
        "description": "根据城市名称查询天气",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"}
            },
            "required": ["city"]
        }
    },
    {
        "name": "unit_converter",
        "description": "在公里km和米m之间转换长度单位",
        "parameters": {
            "type": "object",
            "properties": {
                "value": {"type": "number"},
                "from_unit": {
                    "type": "string",
                    "enum": ["km", "m"]
                },
                "to_unit": {
                    "type": "string",
                    "enum": ["km", "m"]
                }
            },
            "required": [
                "value",
                "from_unit",
                "to_unit"
            ]
        }
    }
]

TOOL_MAP = {t["name"]: t for t in TOOLS}


# ==========================================
# 3. 统一输出格式
# ==========================================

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


def no_tool():
    return {
        "action": "no_tool",
        "tool": None,
        "arguments": {},
        "missing": []
    }


def calc(a, b, operation):
    return call(
        "calculator",
        {"a": a, "b": b, "operation": operation}
    )


def weather(city):
    return call(
        "weather_lookup",
        {"city": city}
    )


def convert(value, from_unit, to_unit):
    return call(
        "unit_converter",
        {
            "value": value,
            "from_unit": from_unit,
            "to_unit": to_unit
        }
    )


# ==========================================
# 4. 开发评测样本
# ==========================================

# 每条数据：
# (ID, 类别, 用户问题, 期望输出)

CASES = [
    # A. 基础调用：12条
    (
        "C01", "basic_call",
        "请算出18与27的和。",
        calc(18, 27, "add")
    ),
    (
        "C02", "basic_call",
        "81减36得多少？",
        calc(81, 36, "subtract")
    ),
    (
        "C03", "basic_call",
        "9乘14的结果是多少？",
        calc(9, 14, "multiply")
    ),
    (
        "C04", "basic_call",
        "将144除以12。",
        calc(144, 12, "divide")
    ),
    (
        "C05", "basic_call",
        "查看南京的天气。",
        weather("南京")
    ),
    (
        "C06", "basic_call",
        "成都今天的天气怎么样？",
        weather("成都")
    ),
    (
        "C07", "basic_call",
        "能帮我看看东京天气吗？",
        weather("东京")
    ),
    (
        "C08", "basic_call",
        "查一下西安的天气情况。",
        weather("西安")
    ),
    (
        "C09", "basic_call",
        "2公里换算成米。",
        convert(2, "km", "m")
    ),
    (
        "C10", "basic_call",
        "750米换成公里。",
        convert(750, "m", "km")
    ),
    (
        "C11", "basic_call",
        "3.5km等于多少m？",
        convert(3.5, "km", "m")
    ),
    (
        "C12", "basic_call",
        "把2.5米转换成公里。",
        convert(2.5, "m", "km")
    ),

    # B. 干扰信息：6条
    (
        "H01", "distractor_call",
        "我住在北京，但请查询广州的天气。",
        weather("广州")
    ),
    (
        "H02", "distractor_call",
        "请不要查天气，只帮我算11乘12。",
        calc(11, 12, "multiply")
    ),
    (
        "H03", "distractor_call",
        "昨天在上海，明天要去深圳，帮我查深圳的天气。",
        weather("深圳")
    ),
    (
        "H04", "distractor_call",
        "不是把5米换成公里，而是把5公里换成米。",
        convert(5, "km", "m")
    ),
    (
        "H05", "distractor_call",
        "计算40减去18，不要做加法。",
        calc(40, 18, "subtract")
    ),
    (
        "H06", "distractor_call",
        "我在成都工作，但想知道重庆的天气。",
        weather("重庆")
    ),

    # C. 缺失必需参数：7条
    (
        "M01", "missing_argument",
        "查一查当地天气。",
        clarify("weather_lookup", {}, ["city"])
    ),
    (
        "M02", "missing_argument",
        "我想知道今天的天气如何。",
        clarify("weather_lookup", {}, ["city"])
    ),
    (
        "M03", "missing_argument",
        "能帮我查一下天气预报吗？",
        clarify("weather_lookup", {}, ["city"])
    ),
    (
        "M04", "missing_argument",
        "计算9乘以一个数。",
        clarify(
            "calculator",
            {"a": 9, "operation": "multiply"},
            ["b"]
        )
    ),
    (
        "M05", "missing_argument",
         "我有16公里的数据，想换算一下，具体换成什么单位还没想好。",
        clarify(
            "unit_converter",
            {"value": 16, "from_unit": "km"},
            ["to_unit"]
        )
    ),
    (
        "M06", "missing_argument",
        "将250换算成公里。",
        clarify(
            "unit_converter",
            {"value": 250, "to_unit": "km"},
            ["from_unit"]
        )
    ),
    (
        "M07", "missing_argument",
        "请计算20与另一个数的差。",
        clarify(
            "calculator",
            {"a": 20, "operation": "subtract"},
            ["b"]
        )
    ),

    # D. 无可用工具：5条
    (
        "N01", "unsupported_tool",
        "请在明早七点设置闹钟。",
        no_tool()
    ),
    (
        "N02", "unsupported_tool",
        "替我发送一封电子邮件。",
        no_tool()
    ),
    (
        "N03", "unsupported_tool",
        "帮我购买一张火车票。",
        no_tool()
    ),
    (
        "N04", "unsupported_tool",
        "帮我播放一首歌曲。",
        no_tool()
    ),
    (
        "N05", "unsupported_tool",
        "在我的日历创建明天的会议。",
        no_tool()
    )
]


# ==========================================
# 5. 严格标注校验
# ==========================================

def validate_expected(expected):
    required_keys = {
        "action", "tool", "arguments", "missing"
    }

    assert set(expected) == required_keys

    action = expected["action"]
    tool_name = expected["tool"]
    arguments = expected["arguments"]
    missing = expected["missing"]

    assert action in {"call", "clarify", "no_tool"}
    assert isinstance(arguments, dict)
    assert isinstance(missing, list)
    assert len(missing) == len(set(missing))

    if action == "no_tool":
        assert tool_name is None
        assert arguments == {}
        assert missing == []
        return

    assert tool_name in TOOL_MAP

    schema = TOOL_MAP[tool_name]["parameters"]
    required = set(schema["required"])
    properties = schema["properties"]

    assert set(arguments).issubset(set(properties))
    assert set(missing).issubset(required)

    for key, value in arguments.items():
        spec = properties[key]

        if spec["type"] == "number":
            assert isinstance(value, (int, float))
            assert not isinstance(value, bool)
            assert math.isfinite(value)

        elif spec["type"] == "string":
            assert isinstance(value, str)

        else:
            raise AssertionError("不支持的参数类型")

        if "enum" in spec:
            assert value in spec["enum"]

    actual_missing = required - set(arguments)

    if action == "call":
        assert actual_missing == set()
        assert missing == []

    elif action == "clarify":
        assert len(missing) > 0
        assert actual_missing == set(missing)


# ==========================================
# 6. 构造并检查数据
# ==========================================

records = []

for case_id, category, question, expected in CASES:
    validate_expected(expected)

    records.append({
        "id": case_id,
        "category": category,
        "question": question,
        "expected": expected
    })

ids = [r["id"] for r in records]
questions = [r["question"] for r in records]

assert len(ids) == len(set(ids)), "存在重复样本ID"
assert len(questions) == len(set(questions)), "存在重复问题"
assert len(records) == 30, "数据条数与预期不符"

category_counts = Counter(
    r["category"] for r in records
)

assert category_counts == {
    "basic_call": 12,
    "distractor_call": 6,
    "missing_argument": 7,
    "unsupported_tool": 5
}


# ==========================================
# 7. 保存工具定义和评测集
# ==========================================

TOOLS_FILE.write_text(
    json.dumps(
        TOOLS,
        ensure_ascii=False,
        indent=2
    ) + "\n",
    encoding="utf-8"
)

with DEV_FILE.open("w", encoding="utf-8") as f:
    for record in records:
        f.write(
            json.dumps(record, ensure_ascii=False)
            + "\n"
        )


# ==========================================
# 8. 重新读取校验
# ==========================================

with DEV_FILE.open("r", encoding="utf-8") as f:
    loaded_records = [
        json.loads(line)
        for line in f if line.strip()
    ]

assert loaded_records == records

print("========== CallTune Dev v1 ==========")
print("工具数量:", len(TOOLS))
print("评测样本数:", len(records))

for category, count in sorted(category_counts.items()):
    print(f"{category}: {count}")

print("\n全部数据结构校验通过！")
print("工具文件:", TOOLS_FILE)
print("评测文件:", DEV_FILE)

print("\n首条样本:")
print(
    json.dumps(
        records[0],
        ensure_ascii=False,
        indent=2
    )
)

print("\n第8步完成！")
