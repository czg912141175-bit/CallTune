
import os
os.environ["HF_HUB_OFFLINE"] = "1"

import json
import csv
import time
import hashlib
from pathlib import Path
from datetime import datetime, timezone

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

from peft import PeftModel


# ============================================================
# 1. 实验配置
# ============================================================

ROOT = Path(__file__).resolve().parent

MODEL_NAME = "Qwen/Qwen3-1.7B"

ADAPTER_DIR = (
    ROOT / "checkpoints"
    / "calltune_qlora_pilot_v2"
    / "best_adapter"
)

TRAIN_FILE = (
    ROOT / "data" / "sft_pilot_v0"
    / "train_messages.jsonl"
)

VAL_FILE = (
    ROOT / "data" / "sft_pilot_v0"
    / "val_messages.jsonl"
)

EVAL_FILE = (
    ROOT / "data" / "eval"
    / "dev_v1.jsonl"
)

TOOLS_FILE = ROOT / "data" / "tools_v1.json"

REPORT_DIR = ROOT / "reports"

REPORT_PATH = (
    REPORT_DIR
    / "eval_dev_v1_base_vs_qlora_v2.json"
)

CSV_PATH = (
    REPORT_DIR
    / "eval_dev_v1_base_vs_qlora_v2.csv"
)

RECORD_DIR = (
    REPORT_DIR
    / "eval_dev_v1_records_v2"
)

DEVICE = "cuda:0"

MAX_NEW_TOKENS = 96

PAD_TOKEN_ID = None
EOS_TOKEN_ID = None

EXPECTED_KEYS = {
    "action",
    "tool",
    "arguments",
    "missing"
}

METRIC_NAMES = [
    "json_validity",
    "protocol_validity",
    "action_accuracy",
    "tool_accuracy",
    "argument_accuracy",
    "missing_accuracy",
    "exact_match"
]


# ============================================================
# 2. 基础检查
# ============================================================

assert torch.cuda.is_available(), "CUDA 不可用"

assert ADAPTER_DIR.is_dir(), (
    f"Adapter 不存在: {ADAPTER_DIR}"
)

assert (ADAPTER_DIR / "adapter_config.json").is_file()
assert (ADAPTER_DIR / "adapter_model.safetensors").is_file()

for path in [
    TRAIN_FILE,
    VAL_FILE,
    EVAL_FILE,
    TOOLS_FILE
]:
    assert path.is_file(), f"文件不存在: {path}"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
RECORD_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("CallTune Base vs QLoRA Evaluation")
print("=" * 60)

print("模型:", MODEL_NAME)
print("GPU:", torch.cuda.get_device_name(0))
print(
    "显存:",
    round(
        torch.cuda.get_device_properties(0).total_memory
        / 1024**3,
        2
    ),
    "GB"
)


# ============================================================
# 3. 数据读取
# ============================================================

def load_jsonl(path):

    records = []

    with path.open("r", encoding="utf-8") as f:

        for line_no, line in enumerate(f, 1):

            if not line.strip():
                continue

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path} 第 {line_no} 行 JSON 错误"
                ) from exc

    return records


train_records = load_jsonl(TRAIN_FILE)
val_records = load_jsonl(VAL_FILE)
eval_records = load_jsonl(EVAL_FILE)

assert len(train_records) == 160
assert len(val_records) == 40
assert len(eval_records) == 30

assert len({
    item["id"] for item in eval_records
}) == len(eval_records), "评估集存在重复 ID"


# ============================================================
# 4. 获取训练使用的 System Prompt
# ============================================================

def get_unique_system_prompt(records, name):

    prompts = set()

    for item in records:

        messages = item["messages"]

        assert [
            m["role"] for m in messages
        ] == [
            "system",
            "user",
            "assistant"
        ], f"{name} 消息角色错误: {item['id']}"

        prompts.add(messages[0]["content"])

    assert len(prompts) == 1, (
        f"{name} 存在多个 System Prompt"
    )

    return next(iter(prompts))


train_prompt = get_unique_system_prompt(
    train_records,
    "Train"
)

val_prompt = get_unique_system_prompt(
    val_records,
    "Val"
)

assert train_prompt == val_prompt, (
    "Train 和 Val System Prompt 不一致"
)

SYSTEM_PROMPT = train_prompt

prompt_hash = hashlib.sha256(
    SYSTEM_PROMPT.encode("utf-8")
).hexdigest()

print("\n========== Prompt 检查 ==========")
print("Train:", len(train_records))
print("Val:", len(val_records))
print("System Prompt 一致: PASS")
print("Prompt SHA256:", prompt_hash[:16])


# ============================================================
# 5. 加载工具 Schema
# ============================================================

TOOLS = json.loads(
    TOOLS_FILE.read_text(encoding="utf-8")
)

TOOL_SCHEMAS = {
    item["name"]: item["parameters"]
    for item in TOOLS
}

print("\n可用工具:", list(TOOL_SCHEMAS.keys()))


# ============================================================
# 6. 检查评估集
# ============================================================

for item in eval_records:

    assert {
        "id",
        "category",
        "question",
        "expected"
    }.issubset(item.keys())

    expected = item["expected"]

    assert set(expected.keys()) == EXPECTED_KEYS

    assert expected["action"] in [
        "call",
        "clarify",
        "no_tool"
    ]

print("\n========== 评估数据 ==========")

categories = {}

for item in eval_records:

    category = item["category"]

    categories[category] = (
        categories.get(category, 0) + 1
    )

for category, count in categories.items():

    print(f"{category}: {count}")

print("总样本:", len(eval_records))


# ============================================================
# 7. 加载 Tokenizer
# ============================================================

print("\n========== 加载 Tokenizer ==========")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    local_files_only=True
)

PAD_TOKEN_ID = tokenizer.eos_token_id
EOS_TOKEN_ID = tokenizer.eos_token_id

assert PAD_TOKEN_ID is not None
assert EOS_TOKEN_ID is not None

print("Tokenizer 加载成功")
print("词表大小:", len(tokenizer))
print("PAD Token:", PAD_TOKEN_ID)
print("EOS Token:", EOS_TOKEN_ID)


# ============================================================
# 8. 构造统一输入
# ============================================================

def make_input(question):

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

    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
        return_dict=True
    )

    input_ids = encoded["input_ids"].to(DEVICE)

    attention_mask = encoded.get(
        "attention_mask"
    )

    if attention_mask is None:

        attention_mask = torch.ones_like(
            input_ids
        )

    else:

        attention_mask = attention_mask.to(DEVICE)

    return input_ids, attention_mask


# ============================================================
# 9. 单条样本推理
# ============================================================

@torch.inference_mode()
def generate_one(model, question):

    input_ids, attention_mask = make_input(
        question
    )

    torch.cuda.synchronize()

    started = time.perf_counter()

    outputs = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        pad_token_id=PAD_TOKEN_ID,
        eos_token_id=EOS_TOKEN_ID
    )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - started

    generated_ids = outputs[
        0,
        input_ids.shape[1]:
    ]

    raw_output = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    ).strip()

    return raw_output, elapsed


# ============================================================
# 10. JSON 解析
# ============================================================

def parse_output(raw_output):

    try:

        parsed = json.loads(raw_output)

        return parsed, True

    except (
        json.JSONDecodeError,
        TypeError,
        ValueError
    ):

        return None, False


# ============================================================
# 11. 输出协议检查
# ============================================================

def validate_protocol(parsed):

    if not isinstance(parsed, dict):
        return False

    if set(parsed.keys()) != EXPECTED_KEYS:
        return False

    action = parsed["action"]
    tool = parsed["tool"]
    arguments = parsed["arguments"]
    missing = parsed["missing"]

    if action not in [
        "call",
        "clarify",
        "no_tool"
    ]:
        return False

    if not isinstance(arguments, dict):
        return False

    if not isinstance(missing, list):
        return False

    if not all(
        isinstance(x, str)
        for x in missing
    ):
        return False

    if len(missing) != len(set(missing)):
        return False

    # no_tool
    if action == "no_tool":

        return (
            tool is None
            and arguments == {}
            and missing == []
        )

    # call / clarify
    if not isinstance(tool, str):
        return False

    if tool not in TOOL_SCHEMAS:
        return False

    schema = TOOL_SCHEMAS[tool]

    properties = set(
        schema["properties"].keys()
    )

    required = set(
        schema["required"]
    )

    argument_keys = set(arguments.keys())
    missing_keys = set(missing)

    if not argument_keys.issubset(properties):
        return False

    if not missing_keys.issubset(required):
        return False

    if argument_keys.intersection(missing_keys):
        return False

    expected_missing = required - argument_keys

    if missing_keys != expected_missing:
        return False

    if action == "call":

        return len(missing) == 0

    if action == "clarify":

        return len(missing) > 0

    return False


# ============================================================
# 12. 单样本指标
# ============================================================

def calculate_sample_metrics(
    parsed,
    json_valid,
    expected
):

    protocol_valid = validate_protocol(parsed)

    if not isinstance(parsed, dict):

        parsed = {}

    action_correct = (
        parsed.get("action") == expected["action"]
    )

    tool_correct = (
        parsed.get("tool") == expected["tool"]
    )

    argument_correct = (
        parsed.get("arguments") == expected["arguments"]
    )

    missing_correct = (
        parsed.get("missing") == expected["missing"]
    )

    exact_match = (
        json_valid
        and protocol_valid
        and parsed == expected
    )

    return {
        "json_validity": json_valid,
        "protocol_validity": protocol_valid,
        "action_accuracy": action_correct,
        "tool_accuracy": tool_correct,
        "argument_accuracy": argument_correct,
        "missing_accuracy": missing_correct,
        "exact_match": exact_match
    }


# ============================================================
# 13. 完整数据集评估
# ============================================================

def evaluate_model(model, model_name):

    print("\n" + "=" * 60)
    print(f"开始评估: {model_name}")
    print("=" * 60)

    model.eval()

    torch.cuda.reset_peak_memory_stats()

    results = []

    total_start = time.perf_counter()

    for index, item in enumerate(
        eval_records,
        1
    ):

        raw_output, elapsed = generate_one(
            model,
            item["question"]
        )

        parsed, json_valid = parse_output(
            raw_output
        )

        metrics = calculate_sample_metrics(
            parsed,
            json_valid,
            item["expected"]
        )

        result = {
            "id": item["id"],
            "category": item["category"],
            "question": item["question"],
            "expected": item["expected"],
            "raw_output": raw_output,
            "parsed_output": parsed,
            "json_valid": json_valid,
            "protocol_valid": metrics[
                "protocol_validity"
            ],
            "metrics": metrics,
            "latency_seconds": round(elapsed, 4)
        }

        results.append(result)

        print(
            f"[{model_name} "
            f"{index:02d}/{len(eval_records)}] "
            f"{item['id']} | "
            f"JSON={'PASS' if json_valid else 'FAIL'} | "
            f"Protocol={'PASS' if metrics['protocol_validity'] else 'FAIL'} | "
            f"Exact={'PASS' if metrics['exact_match'] else 'FAIL'} | "
            f"{elapsed:.2f}s"
        )

    torch.cuda.synchronize()

    total_elapsed = (
        time.perf_counter() - total_start
    )

    peak_memory = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )

    return results, {
        "total_seconds": round(total_elapsed, 3),
        "average_seconds": round(
            total_elapsed / len(eval_records),
            4
        ),
        "peak_memory_gb": round(
            peak_memory,
            3
        )
    }


# ============================================================
# 14. 汇总指标
# ============================================================

def summarize_results(results):

    total = len(results)

    metrics_summary = {}

    for metric in METRIC_NAMES:

        correct = sum(
            bool(item["metrics"][metric])
            for item in results
        )

        metrics_summary[metric] = {
            "correct": correct,
            "total": total,
            "accuracy": round(
                correct / total,
                6
            )
        }

    category_summary = {}

    for category in sorted(
        set(item["category"] for item in results)
    ):

        subset = [
            item for item in results
            if item["category"] == category
        ]

        category_metrics = {}

        for metric in METRIC_NAMES:

            correct = sum(
                bool(item["metrics"][metric])
                for item in subset
            )

            category_metrics[metric] = {
                "correct": correct,
                "total": len(subset),
                "accuracy": round(
                    correct / len(subset),
                    6
                )
            }

        category_summary[category] = {
            "samples": len(subset),
            "metrics": category_metrics
        }

    return {
        "samples": total,
        "metrics": metrics_summary,
        "categories": category_summary,
        "total_latency_seconds": round(
            sum(
                item["latency_seconds"]
                for item in results
            ),
            3
        )
    }


# ============================================================
# 15. 保存逐样本记录
# ============================================================

def save_jsonl(path, records):

    with path.open(
        "w",
        encoding="utf-8"
    ) as f:

        for item in records:

            f.write(
                json.dumps(
                    item,
                    ensure_ascii=False
                ) + "\n"
            )


def save_predictions(results, model_name):

    path = (
        RECORD_DIR
        / f"{model_name.lower()}_predictions.jsonl"
    )

    save_jsonl(path, results)

    print("逐样本记录:", path)


# ============================================================
# 16. 加载 NF4 Base Model
# ============================================================

print("\n" + "=" * 60)
print("加载 Qwen3-1.7B NF4 Base Model")
print("=" * 60)

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16
)

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    local_files_only=True,
    quantization_config=quant_config,
    device_map={"": 0},
    dtype=torch.float16
)

base_model.eval()

print("Base Model 加载成功")

print(
    "4bit 状态:",
    getattr(
        base_model,
        "is_loaded_in_4bit",
        "Unavailable"
    )
)


# ============================================================
# 17. Base Model 评估
# ============================================================

base_results, base_runtime = evaluate_model(
    base_model,
    "Base"
)

base_summary = summarize_results(
    base_results
)

save_predictions(
    base_results,
    "base"
)


# ============================================================
# 18. 加载 QLoRA Adapter
# ============================================================

print("\n" + "=" * 60)
print("加载 QLoRA Adapter")
print("=" * 60)

qlora_model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_DIR,
    is_trainable=False
)

qlora_model.eval()

print("QLoRA Adapter 加载成功")


# ============================================================
# 19. QLoRA Model 评估
# ============================================================

qlora_results, qlora_runtime = evaluate_model(
    qlora_model,
    "QLoRA"
)

qlora_summary = summarize_results(
    qlora_results
)

save_predictions(
    qlora_results,
    "qlora"
)


# ============================================================
# 20. 对照分析
# ============================================================

comparison = {}

for metric in METRIC_NAMES:

    base_acc = base_summary[
        "metrics"
    ][metric]["accuracy"]

    qlora_acc = qlora_summary[
        "metrics"
    ][metric]["accuracy"]

    comparison[metric] = {
        "base_accuracy": base_acc,
        "qlora_accuracy": qlora_acc,
        "improvement_pp": round(
            (qlora_acc - base_acc) * 100,
            2
        )
    }


# ============================================================
# 21. 保存最终 JSON 报告
# ============================================================

report = {
    "experiment": (
        "calltune_dev_v1_base_vs_qlora_v2"
    ),

    "created_at_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "model": MODEL_NAME,

    "adapter_path": str(ADAPTER_DIR),

    "dataset": {
        "name": "dev_v1",
        "samples": len(eval_records),
        "categories": categories,
        "path": str(EVAL_FILE)
    },

    "protocol": {
        "system_prompt_source": (
            "data/sft_pilot_v0/"
            "train_messages.jsonl"
        ),
        "train_val_prompt_identical": True,
        "system_prompt_sha256": prompt_hash,
        "enable_thinking": False,
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "pad_token_id": PAD_TOKEN_ID,
        "eos_token_id": EOS_TOKEN_ID,
        "quantization": "NF4",
        "double_quant": True,
        "compute_dtype": "float16"
    },

    "runtime": {
        "gpu": torch.cuda.get_device_name(0),
        "base": base_runtime,
        "qlora": qlora_runtime
    },

    "base": base_summary,

    "qlora": qlora_summary,

    "comparison": comparison
}

REPORT_PATH.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2
    ) + "\n",
    encoding="utf-8"
)


# ============================================================
# 22. 保存 CSV 对照结果
# ============================================================

csv_rows = []

for base_item, qlora_item in zip(
    base_results,
    qlora_results
):

    assert base_item["id"] == qlora_item["id"]

    row = {
        "id": base_item["id"],
        "category": base_item["category"],
        "question": base_item["question"],
        "expected_json": json.dumps(
            base_item["expected"],
            ensure_ascii=False
        ),
        "base_raw": base_item["raw_output"],
        "base_parsed_json": json.dumps(
            base_item["parsed_output"],
            ensure_ascii=False
        ),
        "qlora_raw": qlora_item["raw_output"],
        "qlora_parsed_json": json.dumps(
            qlora_item["parsed_output"],
            ensure_ascii=False
        )
    }

    for metric in METRIC_NAMES:

        row[f"base_{metric}"] = (
            base_item["metrics"][metric]
        )

        row[f"qlora_{metric}"] = (
            qlora_item["metrics"][metric]
        )

    csv_rows.append(row)


with CSV_PATH.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(csv_rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(csv_rows)


# ============================================================
# 23. 输出最终结果
# ============================================================

print("\n")
print("=" * 75)
print("CallTune Base vs QLoRA 最终评估结果")
print("=" * 75)

print(
    f"{'Metric':<22}"
    f"{'Base':>12}"
    f"{'QLoRA':>12}"
    f"{'Improvement':>16}"
)

print("-" * 75)

for metric in METRIC_NAMES:

    item = comparison[metric]

    print(
        f"{metric:<22}"
        f"{item['base_accuracy'] * 100:>11.2f}%"
        f"{item['qlora_accuracy'] * 100:>11.2f}%"
        f"{item['improvement_pp']:>+14.2f}pp"
    )

print("-" * 75)

print("\n========== 运行资源 ==========")

print(
    "Base 总耗时:",
    base_runtime["total_seconds"],
    "秒"
)

print(
    "QLoRA 总耗时:",
    qlora_runtime["total_seconds"],
    "秒"
)

print(
    "Base 峰值显存:",
    base_runtime["peak_memory_gb"],
    "GB"
)

print(
    "QLoRA 峰值显存:",
    qlora_runtime["peak_memory_gb"],
    "GB"
)

print("\n========== 输出文件 ==========")

print("JSON 报告:", REPORT_PATH)
print("CSV 报告:", CSV_PATH)
print("逐样本目录:", RECORD_DIR)

print("\n========== 实验完成 ==========")
print("Base Model:", len(base_results), "条")
print("QLoRA Model:", len(qlora_results), "条")
print("Prompt 一致性: PASS")
print("评估样本一致性: PASS")
print("实验状态: SUCCESS")
