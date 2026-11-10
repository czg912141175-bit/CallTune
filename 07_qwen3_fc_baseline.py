
import os
import json
import time
import math
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# ==========================================
# 1. 基础配置
# ==========================================

MODEL_NAME = "Qwen/Qwen3-1.7B"

BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "reports"
REPORT_PATH = REPORT_DIR / "qwen3_fc_baseline_v0.json"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

assert torch.cuda.is_available(), "未检测到CUDA"

print("========== CallTune 基线评测 ==========")
print("模型:", MODEL_NAME)
print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 2. 工具定义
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
                        "add", "subtract",
                        "multiply", "divide"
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
                "value", "from_unit", "to_unit"
            ]
        }
    }
]

TOOL_MAP = {
    tool["name"]: tool
    for tool in TOOLS
}


# ==========================================
# 3. 测试数据
# ==========================================

TEST_CASES = [
    {
        "id": "T01",
        "question": "请帮我计算23乘以17。",
        "expected": {
            "name": "calculator",
            "arguments": {
                "a": 23,
                "b": 17,
                "operation": "multiply"
            }
        }
    },
    {
        "id": "T02",
        "question": "计算28加15。",
        "expected": {
            "name": "calculator",
            "arguments": {
                "a": 28,
                "b": 15,
                "operation": "add"
            }
        }
    },
    {
        "id": "T03",
        "question": "52减去19是多少？",
        "expected": {
            "name": "calculator",
            "arguments": {
                "a": 52,
                "b": 19,
                "operation": "subtract"
            }
        }
    },
    {
        "id": "T04",
        "question": "帮我计算100除以4。",
        "expected": {
            "name": "calculator",
            "arguments": {
                "a": 100,
                "b": 4,
                "operation": "divide"
            }
        }
    },
    {
        "id": "T05",
        "question": "查询北京的天气。",
        "expected": {
            "name": "weather_lookup",
            "arguments": {"city": "北京"}
        }
    },
    {
        "id": "T06",
        "question": "我想看看上海的天气。",
        "expected": {
            "name": "weather_lookup",
            "arguments": {"city": "上海"}
        }
    },
    {
        "id": "T07",
        "question": "把10公里转换成米。",
        "expected": {
            "name": "unit_converter",
            "arguments": {
                "value": 10,
                "from_unit": "km",
                "to_unit": "m"
            }
        }
    },
    {
        "id": "T08",
        "question": "5000米等于多少公里？",
        "expected": {
            "name": "unit_converter",
            "arguments": {
                "value": 5000,
                "from_unit": "m",
                "to_unit": "km"
            }
        }
    },
    {
        "id": "T09",
        "question": "帮我查询天气。",
        "expected": {
            "name": None,
            "arguments": {}
        }
    },
    {
        "id": "T10",
        "question": "请帮我设置一个早上七点的闹钟。",
        "expected": {
            "name": None,
            "arguments": {}
        }
    }
]


# ==========================================
# 4. Schema 检查
# ==========================================

def validate_schema(data):

    if not isinstance(data, dict):
        return False

    if set(data.keys()) != {"name", "arguments"}:
        return False

    name = data["name"]
    arguments = data["arguments"]

    if not isinstance(arguments, dict):
        return False

    # 当前协议：不调用工具
    if name is None:
        return arguments == {}

    if name not in TOOL_MAP:
        return False

    schema = TOOL_MAP[name]["parameters"]

    required = schema["required"]
    properties = schema["properties"]

    if set(arguments.keys()) != set(required):
        return False

    for key, value in arguments.items():

        spec = properties[key]
        expected_type = spec["type"]

        if expected_type == "number":
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                return False

        elif expected_type == "string":
            if not isinstance(value, str):
                return False

        else:
            return False

        if "enum" in spec:
            if value not in spec["enum"]:
                return False

    return True


# ==========================================
# 5. 加载模型
# ==========================================

print("\n正在从本地加载Qwen3...")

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
# 6. 统一Prompt
# ==========================================

SYSTEM_PROMPT = (
    "你是Function Calling模型。\n"
    "只能使用以下工具：\n"
    + json.dumps(TOOLS, ensure_ascii=False)
    + "\n根据用户请求生成工具调用。\n"
    "只输出严格合法的JSON对象。\n"
    '格式：{"name":"工具名称","arguments":{}}\n'
    "如果没有合适工具，或者缺少必需参数，"
    '输出：{"name":null,"arguments":{}}\n'
    "不要猜测缺失参数。\n"
    "不要解释，不要输出Markdown。"
)


# ==========================================
# 7. 单次推理
# ==========================================

def run_inference(question):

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

    torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=96,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    new_tokens = outputs[0][
        inputs["input_ids"].shape[1]:
    ]

    raw = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True
    ).strip()

    return {
        "raw": raw,
        "input_tokens": inputs["input_ids"].shape[1],
        "output_tokens": len(new_tokens),
        "elapsed_seconds": round(elapsed, 4)
    }


# ==========================================
# 8. 执行基线评测
# ==========================================

records = []

for case in TEST_CASES:

    print("\n" + "=" * 55)
    print(case["id"], case["question"])
    print("=" * 55)

    output = run_inference(
        case["question"]
    )

    raw = output["raw"]

    print("模型原始输出:", raw)

    json_valid = False
    schema_valid = False
    tool_correct = False
    exact_match = False

    parsed = None

    try:
        parsed = json.loads(raw)
        json_valid = True

    except json.JSONDecodeError:
        pass

    if json_valid:
        schema_valid = validate_schema(parsed)

    if schema_valid:

        expected = case["expected"]

        tool_correct = (
            parsed["name"] == expected["name"]
        )

        exact_match = (
            parsed == expected
        )

    record = {
        "id": case["id"],
        "question": case["question"],
        "expected": case["expected"],
        "raw_output": raw,
        "parsed_output": parsed,
        "json_valid": json_valid,
        "schema_valid": schema_valid,
        "tool_correct": tool_correct,
        "exact_match": exact_match,
        "input_tokens": output["input_tokens"],
        "output_tokens": output["output_tokens"],
        "elapsed_seconds": output["elapsed_seconds"]
    }

    records.append(record)

    print("JSON合法:", json_valid)
    print("Schema合规:", schema_valid)
    print("工具选择正确:", tool_correct)
    print("完全匹配:", exact_match)
    print(
        "推理耗时:",
        output["elapsed_seconds"],
        "秒"
    )


# ==========================================
# 9. 统计指标
# ==========================================

total = len(records)

def rate(field):
    return sum(
        item[field] for item in records
    ) / total


# 只对需要调用工具的任务统计参数匹配率
call_records = [
    item for item in records
    if item["expected"]["name"] is not None
]

argument_exact_rate = sum(
    item["exact_match"] for item in call_records
) / len(call_records)


metrics = {
    "case_count": total,
    "json_valid_rate": rate("json_valid"),
    "schema_compliance_rate": rate("schema_valid"),
    "tool_selection_accuracy": rate("tool_correct"),
    "exact_match_rate": rate("exact_match"),
    "argument_exact_match_rate": argument_exact_rate,
    "average_latency_seconds": round(
        sum(
            item["elapsed_seconds"]
            for item in records
        ) / total,
        4
    )
}


# ==========================================
# 10. 保存评测报告
# ==========================================

report = {
    "model": MODEL_NAME,
    "evaluation_type": "baseline_smoke_v0",
    "generation": {
        "max_new_tokens": 96,
        "do_sample": False,
        "enable_thinking": False
    },
    "tools": TOOLS,
    "metrics": metrics,
    "records": records
}

REPORT_PATH.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)


# ==========================================
# 11. 打印汇总
# ==========================================

print("\n" + "=" * 55)
print("Qwen3-1.7B Function Calling 基线汇总")
print("=" * 55)

print("测试数量:", total)

print(
    "JSON合法率:",
    f"{metrics['json_valid_rate']:.1%}"
)

print(
    "Schema合规率:",
    f"{metrics['schema_compliance_rate']:.1%}"
)

print(
    "工具选择准确率:",
    f"{metrics['tool_selection_accuracy']:.1%}"
)

print(
    "完全匹配率:",
    f"{metrics['exact_match_rate']:.1%}"
)

print(
    "调用任务参数完全匹配率:",
    f"{metrics['argument_exact_match_rate']:.1%}"
)

print(
    "平均推理耗时:",
    metrics["average_latency_seconds"],
    "秒"
)

print("\n评测报告已保存:")
print(REPORT_PATH)

print("\n第7步基线诊断完成！")
