
import json
import math
import re
import unicodedata
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent

TOOLS_PATH = ROOT / "data" / "tools_v1.json"
DEV_PATH = ROOT / "data" / "eval" / "dev_v1.jsonl"
DATA_DIR = ROOT / "data" / "sft_pilot_v0"

COUNTS = {"train": 160, "val": 40}

TOOLS = json.loads(
    TOOLS_PATH.read_text(encoding="utf-8")
)
TOOL_MAP = {tool["name"]: tool for tool in TOOLS}


# ==========================================
# 1. 与第9步保持一致的 System Prompt
# ==========================================

SYSTEM_PROMPT = (
    "你是一个严格遵循工具Schema的Function Calling助手。\n"
    "只能从提供的工具中选择，不能编造工具或参数。\n\n"

    "工具定义：\n"
    + json.dumps(TOOLS, ensure_ascii=False)
    + "\n\n"

    "请根据用户请求选择以下三种行为之一：\n"

    "1. call：有合适工具且所有必需参数已知。\n"
    "2. clarify：有合适工具，但缺少必需参数。\n"
    "3. no_tool：没有合适工具。\n\n"

    "输出必须是严格合法的JSON对象，"
    "且恰好包含以下四个字段：\n"

    "action、tool、arguments、missing。\n\n"

    "当action为call时：\n"
    '例如：{"action":"call","tool":"weather_lookup",'
    '"arguments":{"city":"北京"},"missing":[]}\n\n'

    "当action为clarify时：\n"
    "arguments保留用户已经明确提供的有效参数，"
    "missing列出尚未提供的必需参数。\n"
    '例如：{"action":"clarify","tool":"weather_lookup",'
    '"arguments":{},"missing":["city"]}\n\n'

    "当action为no_tool时：\n"
    '输出：{"action":"no_tool","tool":null,'
    '"arguments":{},"missing":[]}\n\n'

    "严禁猜测用户未提供的信息。\n"
    "只输出JSON，不要解释，不要Markdown。"
)


# ==========================================
# 2. 读取 JSONL
# ==========================================

def read_jsonl(path):
    assert path.is_file(), f"缺少文件: {path}"

    with path.open("r", encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def normalize(text):
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"[\W_]+", "", text)


# ==========================================
# 3. 标签 Schema 校验
# ==========================================

def validate_label(label):

    assert isinstance(label, dict)
    assert set(label) == {
        "action", "tool", "arguments", "missing"
    }

    action = label["action"]
    name = label["tool"]
    args = label["arguments"]
    missing = label["missing"]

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
    assert name in TOOL_MAP

    params = TOOL_MAP[name]["parameters"]
    props = params["properties"]
    required = set(params["required"])

    assert set(args).issubset(props)
    assert set(missing).issubset(required)

    for key, value in args.items():
        spec = props[key]

        if spec["type"] == "number":
            assert type(value) in (int, float)
            assert math.isfinite(value)

        elif spec["type"] == "string":
            assert isinstance(value, str)

        else:
            raise AssertionError(
                f"不支持的参数类型: {spec['type']}"
            )

        if "enum" in spec:
            assert value in spec["enum"]

    actual_missing = required - set(args)

    if action == "call":
        assert not actual_missing
        assert missing == []

    else:
        assert actual_missing
        assert set(missing) == actual_missing


# ==========================================
# 4. 初步参数来源检查
# ==========================================

def check_argument_grounding(question, label):
    """
    只检查已知参数是否有文本依据。
    这是基础检查，不等于完整语义审核。
    """

    args = label["arguments"]

    numbers = re.findall(
        r"\d+(?:\.\d+)?", question
    )

    for key in ("a", "b", "value"):
        if key in args:
            value = args[key]

            assert any(
                float(number) == float(value)
                for number in numbers
            ), (
                f"参数 {key}={value} "
                f"未在问题中找到: {question}"
            )

    if "city" in args:
        assert args["city"] in question, (
            f"城市参数缺少文本依据: {question}"
        )


# ==========================================
# 5. 加载并检查所有样本
# ==========================================

def main():

    dev_records = read_jsonl(DEV_PATH)

    seen = {
        normalize(record["question"])
        for record in dev_records
    }

    assert len(seen) == len(dev_records)

    all_messages = {}

    for split, expected_count in COUNTS.items():

        source_path = DATA_DIR / f"{split}.jsonl"
        records = read_jsonl(source_path)

        assert len(records) == expected_count

        output_records = []

        for record in records:

            question = record["question"]
            label = record["expected"]

            validate_label(label)
            check_argument_grounding(question, label)

            key = normalize(question)

            assert key not in seen, (
                f"发现重复问题: {question}"
            )
            seen.add(key)

            assert record["id"].startswith(
                split.upper() + "_"
            )

            answer = json.dumps(
                label,
                ensure_ascii=False,
                separators=(",", ":")
            )

            messages = [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": question
                },
                {
                    "role": "assistant",
                    "content": answer
                }
            ]

            assert json.loads(
                messages[-1]["content"]
            ) == label

            output_records.append({
                "id": record["id"],
                "category": record["category"],
                "messages": messages
            })

        all_messages[split] = output_records

        output_path = (
            DATA_DIR / f"{split}_messages.jsonl"
        )

        with output_path.open(
            "w", encoding="utf-8"
        ) as f:
            for item in output_records:
                f.write(
                    json.dumps(
                        item, ensure_ascii=False
                    ) + "\n"
                )

        assert read_jsonl(output_path) == output_records

        print(f"\n========== {split.upper()} ==========")
        print("样本数量:", len(output_records))
        print(
            "类别分布:",
            dict(Counter(
                r["category"]
                for r in output_records
            ))
        )
        print("文件:", output_path)

    print("\n========== SFT 数据质量检查 ==========")
    print("Train / Val / Dev 文本去重: 通过")
    print("标签 Schema 校验: 通过")
    print("基础参数来源检查: 通过")
    print("Assistant JSON 往返校验: 通过")

    sample = all_messages["val"][0]

    print("\n验证集示例")
    print("ID:", sample["id"])
    print(
        "User:",
        sample["messages"][1]["content"]
    )
    print(
        "Assistant:",
        sample["messages"][2]["content"]
    )

    print("\n第13步完成！")


if __name__ == "__main__":
    main()
