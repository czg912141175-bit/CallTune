
import os
import json
import math
import time
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone

# 强制离线加载模型
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# ==========================================
# 1. 配置
# ==========================================

ROOT = Path(__file__).resolve().parent

MODEL_NAME = "Qwen/Qwen3-1.7B"

TOOLS_PATH = ROOT / "data" / "tools_v1.json"
DEV_PATH = ROOT / "data" / "eval" / "dev_v1.jsonl"

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = REPORT_DIR / "qwen3_fc_dev_v1.json"

MAX_NEW_TOKENS = 160


# ==========================================
# 2. 读取工具与评测集
# ==========================================

assert TOOLS_PATH.is_file(), (
    f"找不到工具文件: {TOOLS_PATH}"
)

assert DEV_PATH.is_file(), (
    f"找不到开发集: {DEV_PATH}"
)

TOOLS = json.loads(
    TOOLS_PATH.read_text(encoding="utf-8")
)

with DEV_PATH.open("r", encoding="utf-8") as f:
    CASES = [
        json.loads(line)
        for line in f
        if line.strip()
    ]

TOOL_MAP = {
    tool["name"]: tool
    for tool in TOOLS
}

assert len(CASES) == 30, (
    f"预期30条，实际{len(CASES)}条"
)

print("========== CallTune Dev v1 评测 ==========")
print("模型:", MODEL_NAME)
print("工具数量:", len(TOOLS))
print("测试数量:", len(CASES))


# ==========================================
# 3. 输出Schema校验
# ==========================================

REQUIRED_OUTPUT_KEYS = {
    "action",
    "tool",
    "arguments",
    "missing"
}


def validate_output(data):

    if not isinstance(data, dict):
        return False

    if set(data.keys()) != REQUIRED_OUTPUT_KEYS:
        return False

    action = data["action"]
    tool_name = data["tool"]
    arguments = data["arguments"]
    missing = data["missing"]

    if action not in {"call", "clarify", "no_tool"}:
        return False

    if not isinstance(arguments, dict):
        return False

    if not isinstance(missing, list):
        return False

    if not all(isinstance(x, str) for x in missing):
        return False

    if len(missing) != len(set(missing)):
        return False

    if action == "no_tool":
        return (
            tool_name is None
            and arguments == {}
            and missing == []
        )

    if tool_name not in TOOL_MAP:
        return False

    schema = TOOL_MAP[tool_name]["parameters"]

    properties = schema["properties"]
    required = set(schema["required"])

    if not set(arguments).issubset(properties):
        return False

    if not set(missing).issubset(required):
        return False

    for key, value in arguments.items():

        spec = properties[key]

        if spec["type"] == "number":
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                return False

        elif spec["type"] == "string":
            if not isinstance(value, str):
                return False

        else:
            return False

        if "enum" in spec:
            if value not in spec["enum"]:
                return False

    actual_missing = required - set(arguments)

    if action == "call":
        return (
            len(actual_missing) == 0
            and missing == []
        )

    if action == "clarify":
        return (
            len(actual_missing) > 0
            and set(missing) == actual_missing
        )

    return False


# ==========================================
# 4. 构造统一Prompt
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
# 5. 加载模型
# ==========================================

assert torch.cuda.is_available(), "未检测到CUDA设备"

print("\nGPU:", torch.cuda.get_device_name(0))
print("正在加载模型...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    local_files_only=True
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    local_files_only=True,
    dtype=torch.float16,
    device_map="auto"
)

model.eval()

print("模型加载成功！")


# ==========================================
# 6. 单条推理
# ==========================================

def infer(question):

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": question
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    generated_ids = outputs[0][
        inputs["input_ids"].shape[1]:
    ]

    raw_output = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    ).strip()

    return {
        "raw_output": raw_output,
        "input_tokens": inputs["input_ids"].shape[1],
        "output_tokens": len(generated_ids),
        "latency_seconds": round(elapsed, 4)
    }


# ==========================================
# 7. 执行开发集评测
# ==========================================

records = []

for index, case in enumerate(CASES, start=1):

    print("\n" + "=" * 60)
    print(
        f"[{index}/{len(CASES)}]",
        case["id"],
        case["category"]
    )
    print("问题:", case["question"])

    result = infer(case["question"])

    raw = result["raw_output"]
    expected = case["expected"]

    parsed = None
    json_valid = False
    schema_valid = False

    try:
        parsed = json.loads(raw)
        json_valid = True

    except json.JSONDecodeError:
        pass

    if json_valid:
        schema_valid = validate_output(parsed)

    action_correct = False
    tool_correct = False
    exact_match = False

    # Action 和工具名称独立评估
    if isinstance(parsed, dict):
        action_correct = (
                parsed.get("action") == expected["action"]
        )

        tool_correct = (
                parsed.get("tool") == expected["tool"]
        )

    # 完全匹配仍要求输出符合 Schema
    if schema_valid:
        exact_match = (
                parsed == expected
        )

    record = {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "expected": expected,
        "raw_output": raw,
        "parsed_output": parsed,
        "json_valid": json_valid,
        "schema_valid": schema_valid,
        "action_correct": action_correct,
        "tool_correct": tool_correct,
        "exact_match": exact_match,
        "input_tokens": result["input_tokens"],
        "output_tokens": result["output_tokens"],
        "latency_seconds": result["latency_seconds"]
    }

    records.append(record)

    print("模型输出:", raw)
    print("JSON合法:", json_valid)
    print("Schema合规:", schema_valid)
    print("Action正确:", action_correct)
    print("工具正确:", tool_correct)
    print("完全匹配:", exact_match)


# ==========================================
# 8. 计算指标
# ==========================================

def calculate_metrics(items):

    n = len(items)

    if n == 0:
        return {}

    def mean_bool(key):
        return sum(
            bool(x[key]) for x in items
        ) / n

    return {
        "count": n,
        "json_valid_rate": mean_bool("json_valid"),
        "schema_valid_rate": mean_bool("schema_valid"),
        "action_accuracy": mean_bool("action_correct"),
        "tool_accuracy": mean_bool("tool_correct"),
        "exact_match_rate": mean_bool("exact_match"),
        "average_latency_seconds": round(
            sum(x["latency_seconds"] for x in items) / n,
            4
        )
    }


overall = calculate_metrics(records)

grouped = defaultdict(list)

for record in records:
    grouped[record["category"]].append(record)

category_metrics = {
    name: calculate_metrics(items)
    for name, items in sorted(grouped.items())
}


# ==========================================
# 9. 保存报告
# ==========================================

report = {
    "model": MODEL_NAME,
    "evaluation": "CallTune dev_v1",
    "created_at_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "protocol": {
        "actions": ["call", "clarify", "no_tool"],
        "enable_thinking": False,
        "do_sample": False,
        "max_new_tokens": MAX_NEW_TOKENS
    },
    "tools": TOOLS,
    "overall_metrics": overall,
    "category_metrics": category_metrics,
    "records": records
}

REPORT_PATH.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2
    ) + "\n",
    encoding="utf-8"
)


# ==========================================
# 10. 结果汇总
# ==========================================

print("\n" + "=" * 60)
print("Qwen3-1.7B / CallTune Dev v1")
print("=" * 60)

print("总样本数:", overall["count"])

print(
    "JSON合法率:",
    f"{overall['json_valid_rate']:.1%}"
)

print(
    "Schema合规率:",
    f"{overall['schema_valid_rate']:.1%}"
)

print(
    "Action准确率:",
    f"{overall['action_accuracy']:.1%}"
)

print(
    "工具名称准确率:",
    f"{overall['tool_accuracy']:.1%}"
)

print(
    "完全匹配率:",
    f"{overall['exact_match_rate']:.1%}"
)

print(
    "平均推理耗时:",
    overall["average_latency_seconds"],
    "秒"
)

print("\n========== 分类别结果 ==========")

for name, metrics in category_metrics.items():

    print(
        f"{name}: "
        f"{metrics['count']}条, "
        f"Action={metrics['action_accuracy']:.1%}, "
        f"Exact={metrics['exact_match_rate']:.1%}"
    )


print("\n========== 错误样本 ==========")

errors = [
    r for r in records
    if not r["exact_match"]
]

if not errors:
    print("本次没有完全匹配错误。")

for item in errors:
    print(
        item["id"],
        item["category"]
    )
    print("问题:", item["question"])
    print("模型:", item["raw_output"])
    print(
        "预期:",
        json.dumps(
            item["expected"],
            ensure_ascii=False
        )
    )
    print("-" * 45)


print("\n报告保存路径:")
print(REPORT_PATH)

print("\n第9步评测完成！")
