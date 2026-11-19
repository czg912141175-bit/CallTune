import json
import unicodedata
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent

OUT = ROOT / "data" / "eval" / "dev_v3_generalization.jsonl"

def load_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def expected(action, tool, arguments=None, missing=None):
    return {
        "action": action,
        "tool": tool,
        "arguments": arguments or {},
        "missing": missing or []
    }

def sample(id, category, question, exp):
    return {
        "id": id,
        "category": category,
        "question": question,
        "expected": exp
    }

records = []

# ==================================================
# 1. Weather: 4 missing arguments + 4 complete calls
# ==================================================

weather_missing = [
    ("W01", "今晚步行通勤是否会遇到明显降水或大风？先查一下天气。"),
    ("W02", "请给我未来两天的气温走势，便于安排衣物。"),
    ("W03", "周末的露天拍摄能不能进行？我想先了解天气。"),
    ("W04", "明早出发前，帮我确认是否有强降雨。"),
]

for sid, question in weather_missing:
    records.append(sample(
        f"DEV_V3_{sid}",
        "missing_argument",
        question,
        expected(
            "clarify",
            "weather_lookup",
            {},
            ["city"]
        )
    ))

weather_calls = [
    ("W05", "查询青岛后天的天气，重点看风速。", "青岛"),
    ("W06", "我刚结束西安的出差，下一站是宁波；查宁波周五的天气。", "宁波"),
    ("W07", "行程终点定在桂林，请看一下当地明天的降雨情况。", "桂林"),
    ("W08", "不用查我现在所在的苏州，我要查询南昌今天的天气。", "南昌"),
]

for sid, question, city in weather_calls:
    records.append(sample(
        f"DEV_V3_{sid}",
        "basic_call",
        question,
        expected(
            "call",
            "weather_lookup",
            {"city": city},
            []
        )
    ))

# ==================================================
# 2. Unit conversion: 4 missing source units
# ==================================================

missing_source = [
    ("U01", "台账里有一条长度记录为18.6，报表规定统一按km填报。",
     18.6, "km"),

    ("U02", "管线长度字段是430，交付规范要求用m作为单位。",
     430, "m"),

    ("U03", "数据库中的距离数值为2.25，导出时请统一标成km。",
     2.25, "km"),

    ("U04", "测点间距记为73.5，成果表的单位栏要求填写m。",
     73.5, "m"),
]

for sid, question, value, target in missing_source:
    records.append(sample(
        f"DEV_V3_{sid}",
        "missing_argument",
        question,
        expected(
            "clarify",
            "unit_converter",
            {
                "value": value,
                "to_unit": target
            },
            ["from_unit"]
        )
    ))

# ==================================================
# 3. Unit conversion: 4 missing target units
# ==================================================

missing_target = [
    ("U05", "仪器显示860 m，麻烦完成换算，目标单位由我稍后确定。",
     860, "m"),

    ("U06", "这条路线全长3.4 km，入库前要转换一下单位。",
     3.4, "km"),

    ("U07", "测距结果为125 m，请改用另一种长度单位表达。",
     125, "m"),

    ("U08", "原始记录标注6.8 km，需要折算后再提交。",
     6.8, "km"),
]

for sid, question, value, source in missing_target:
    records.append(sample(
        f"DEV_V3_{sid}",
        "missing_argument",
        question,
        expected(
            "clarify",
            "unit_converter",
            {
                "value": value,
                "from_unit": source
            },
            ["to_unit"]
        )
    ))

# ==================================================
# 4. Unit conversion: 4 complete calls
# ==================================================

unit_calls = [
    ("U09", "将1.8 km换算成m，写入工程清单。",
     1.8, "km", "m"),

    ("U10", "测绘成果的长度是2450 m，请用km归档。",
     2450, "m", "km"),

    ("U11", "0.36公里转换为米，保留数值精度。",
     0.36, "km", "m"),

    ("U12", "道路长75米，最终请按公里记录。",
     75, "m", "km"),
]

for sid, question, value, source, target in unit_calls:
    records.append(sample(
        f"DEV_V3_{sid}",
        "basic_call",
        question,
        expected(
            "call",
            "unit_converter",
            {
                "value": value,
                "from_unit": source,
                "to_unit": target
            },
            []
        )
    ))

# ==================================================
# 5. Unsupported tools: 4 no_tool cases
# ==================================================

unsupported = [
    ("N01", "帮我订一张周五从南京到杭州的高铁票。"),
    ("N02", "把这段中文内容翻译成日语。"),
    ("N03", "提醒我明天上午九点参加组会。"),
    ("N04", "推荐三本适合初学者的摄影书。"),
]

for sid, question in unsupported:
    records.append(sample(
        f"DEV_V3_{sid}",
        "unsupported_tool",
        question,
        expected(
            "no_tool",
            None,
            {},
            []
        )
    ))

# ==================================================
# 6. Structural validation
# ==================================================

assert len(records) == 24

ids = [r["id"] for r in records]
assert len(set(ids)) == 24

assert all(
    set(r.keys()) == {"id", "category", "question", "expected"}
    for r in records
)

for r in records:
    assert set(r["expected"]) == {
        "action", "tool", "arguments", "missing"
    }

assert Counter(r["category"] for r in records) == {
    "missing_argument": 12,
    "basic_call": 8,
    "unsupported_tool": 4
}

# ==================================================
# 7. Exact and normalized leakage checks
# ==================================================

v0 = load_jsonl(
    ROOT / "data" / "sft_pilot_v0" / "train_messages.jsonl"
)

v12 = load_jsonl(
    ROOT / "data" / "sft_pilot_v1_2" / "train_messages.jsonl"
)

val = load_jsonl(
    ROOT / "data" / "sft_pilot_v1_2" / "val_messages.jsonl"
)

dev1 = load_jsonl(ROOT / "data" / "eval" / "dev_v1.jsonl")
dev2 = load_jsonl(
    ROOT / "data" / "eval" / "dev_v2_missing_argument.jsonl"
)

def get_user_questions(records):
    return [
        next(
            m["content"] for m in r["messages"]
            if m["role"] == "user"
        )
        for r in records
    ]

def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(c for c in text if c.isalnum())

previous_questions = (
    get_user_questions(v0)
    + get_user_questions(v12)
    + get_user_questions(val)
    + [r["question"] for r in dev1]
    + [r["question"] for r in dev2]
)

previous_normalized = {
    normalize(q) for q in previous_questions
}

new_normalized = [normalize(r["question"]) for r in records]

assert len(set(new_normalized)) == 24

overlaps = [
    r["id"] for r in records
    if normalize(r["question"]) in previous_normalized
]

assert not overlaps, f"发现文本泄漏: {overlaps}"

# ==================================================
# 8. Save without overwriting
# ==================================================

if OUT.exists():
    raise FileExistsError(
        f"Dev v3 已存在，拒绝覆盖: {OUT}"
    )

OUT.parent.mkdir(parents=True, exist_ok=True)

with OUT.open("w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print("=" * 60)
print("CallTune Dev v3 BUILD SUCCESS")
print("=" * 60)

print("Total:", len(records))
print("Categories:", dict(Counter(
    r["category"] for r in records
)))

print("Actions:", dict(Counter(
    r["expected"]["action"] for r in records
)))

print("Exact / Normalized Leakage: PASS")
print("Unique IDs: PASS")
print("Schema: PASS")

print("\nOutput:", OUT)
print("\nALL CHECKS PASSED")
