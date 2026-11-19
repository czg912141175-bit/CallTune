# -*- coding: utf-8 -*-
"""
CallTune 四模型双数据集评估
Base / QLoRA v1 / QLoRA v2 / QLoRA v3
Dev v2（诊断集）+ Dev v3（独立构建的泛化检查集）

本脚本沿用 23_evaluate_dev_v2_three_models.py 的：
- Qwen3-1.7B NF4 加载配置
- System Prompt 与 SHA256 检查
- chat template、贪心解码和输出协议
- 七项逐样本指标
- JSONL、CSV、JSON 报告及样本级变化分析

重要解释：
1. Dev v2 已用于前序错误诊断并影响 v1.2 数据增强，只能作为诊断集解释。
2. Dev v3 已进行精确及 NFKC 归一化文本泄漏检查；它是人工构建的小规模泛化检查集，
   不是外部标准基准，也不应据 24 条样本作过强统计推断。
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"

import csv
import hashlib
import json
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)


# ============================================================
# 1. 实验配置
# ============================================================

ROOT = Path(__file__).resolve().parent
MODEL_NAME = "Qwen/Qwen3-1.7B"

ADAPTER_DIRS = {
    "qlora_v1": (
        ROOT / "checkpoints"
        / "calltune_qlora_pilot_v1"
        / "best_adapter"
    ),
    "qlora_v2": (
        ROOT / "checkpoints"
        / "calltune_qlora_pilot_v2"
        / "best_adapter"
    ),
    "qlora_v3": (
        ROOT / "checkpoints"
        / "calltune_qlora_pilot_v3"
        / "best_adapter"
    ),
}

DATA_FILES = {
    "v0_train": ROOT / "data" / "sft_pilot_v0" / "train_messages.jsonl",
    "v0_val": ROOT / "data" / "sft_pilot_v0" / "val_messages.jsonl",
    "v1_1_train": ROOT / "data" / "sft_pilot_v1_1" / "train_messages.jsonl",
    "v1_1_val": ROOT / "data" / "sft_pilot_v1_1" / "val_messages.jsonl",
    "v1_2_train": ROOT / "data" / "sft_pilot_v1_2" / "train_messages.jsonl",
    "v1_2_val": ROOT / "data" / "sft_pilot_v1_2" / "val_messages.jsonl",
    "dev_v1": ROOT / "data" / "eval" / "dev_v1.jsonl",
    "dev_v2": ROOT / "data" / "eval" / "dev_v2_missing_argument.jsonl",
    "dev_v3": ROOT / "data" / "eval" / "dev_v3_generalization.jsonl",
    "tools": ROOT / "data" / "tools_v1.json",
}

DATASET_CONFIG = {
    "dev_v2": {
        "name": "dev_v2_missing_argument",
        "path": DATA_FILES["dev_v2"],
        "expected_categories": {
            "missing_argument": 8,
            "basic_call": 4,
        },
        "role": "diagnostic_only",
        "interpretation": (
            "此前诊断结果已用于指导 v1.2 数据增强；"
            "该集合不作为独立泛化测试集。"
        ),
    },
    "dev_v3": {
        "name": "dev_v3_generalization",
        "path": DATA_FILES["dev_v3"],
        "expected_categories": {
            "missing_argument": 12,
            "basic_call": 8,
            "unsupported_tool": 4,
        },
        "role": "manually_curated_generalization_check",
        "interpretation": (
            "独立构建并完成精确/NFKC 归一化文本泄漏检查的人工测试集；"
            "样本量为 24，不是外部标准基准。"
        ),
    },
}

EXPECTED_PROMPT_HASH_PREFIX = "bb642cb4019b2b00"
DEVICE = "cuda:0"
MAX_NEW_TOKENS = 96
PAD_TOKEN_ID = None
EOS_TOKEN_ID = None

EXPECTED_KEYS = {"action", "tool", "arguments", "missing"}
METRIC_NAMES = [
    "json_validity",
    "protocol_validity",
    "action_accuracy",
    "tool_accuracy",
    "argument_accuracy",
    "missing_accuracy",
    "exact_match",
]
MODEL_ORDER = ["base", "qlora_v1", "qlora_v2", "qlora_v3"]
MODEL_LABELS = {
    "base": "Base",
    "qlora_v1": "QLoRA_v1",
    "qlora_v2": "QLoRA_v2",
    "qlora_v3": "QLoRA_v3",
}
MODEL_PAIRS = [
    ("base", "qlora_v1", "base_to_v1"),
    ("base", "qlora_v2", "base_to_v2"),
    ("base", "qlora_v3", "base_to_v3"),
    ("qlora_v1", "qlora_v2", "v1_to_v2"),
    ("qlora_v2", "qlora_v3", "v2_to_v3"),
    ("qlora_v1", "qlora_v3", "v1_to_v3"),
]

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
REPORT_DIR = ROOT / "reports"
RUN_DIR = REPORT_DIR / f"eval_four_models_dev_v2_v3_{RUN_ID}"
RECORD_ROOT = RUN_DIR / "records"


# ============================================================
# 2. 通用数据读取与完整性检查
# ============================================================

def load_jsonl(path):
    path = Path(path)
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path} 第 {line_no} 行 JSON 格式错误"
                ) from exc
    return records


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_user_question(record):
    messages = record["messages"]
    user_messages = [
        message["content"]
        for message in messages
        if message.get("role") == "user"
    ]
    assert len(user_messages) == 1, (
        f"样本 {record.get('id')} 必须且只能有一条 user 消息"
    )
    return user_messages[0]


def normalize_question(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(char for char in text if char.isalnum())


def get_unique_system_prompt(records, name):
    prompts = set()

    for record in records:
        messages = record["messages"]
        roles = [message.get("role") for message in messages]
        assert roles == ["system", "user", "assistant"], (
            f"{name} 消息角色/顺序错误: {record.get('id')} -> {roles}"
        )
        prompts.add(messages[0]["content"])

    assert len(prompts) == 1, f"{name} 存在多个 System Prompt"
    return next(iter(prompts))


def check_unique_ids(records, name):
    ids = [record["id"] for record in records]
    assert len(ids) == len(set(ids)), f"{name} 存在重复 ID"
    return set(ids)


def check_split_isolation(train, val, name):
    train_ids = check_unique_ids(train, f"{name} Train")
    val_ids = check_unique_ids(val, f"{name} Val")
    assert not (train_ids & val_ids), f"{name} Train / Val ID 泄漏"


def check_version_preservation(old_records, new_records, old_name, new_name):
    old_map = {record["id"]: record for record in old_records}
    new_map = {record["id"]: record for record in new_records}

    missing = set(old_map) - set(new_map)
    changed = [
        item_id
        for item_id in old_map.keys() & new_map.keys()
        if old_map[item_id] != new_map[item_id]
    ]

    assert not missing, (
        f"{new_name} 未保留 {old_name} 原始 ID: {sorted(missing)[:10]}"
    )
    assert not changed, (
        f"{new_name} 修改了 {old_name} 原始样本: {sorted(changed)[:10]}"
    )

    added = set(new_map) - set(old_map)
    return {
        "old_count": len(old_records),
        "new_count": len(new_records),
        "preserved": len(old_map),
        "added": len(added),
        "removed": len(missing),
        "changed": len(changed),
    }


def records_questions(records):
    return [get_user_question(record) for record in records]


def assert_no_question_leakage(dev_records, reference_questions, label):
    reference_normalized = {
        normalize_question(question)
        for question in reference_questions
    }

    overlaps = [
        record["id"]
        for record in dev_records
        if normalize_question(record["question"]) in reference_normalized
    ]

    assert not overlaps, (
        f"{label} 发现精确/NFKC 归一化问题泄漏: {overlaps}"
    )


# ============================================================
# 3. 路径、Adapter、数据版本和 Prompt 预检
# ============================================================

assert torch.cuda.is_available(), "CUDA 不可用"

for key, path in DATA_FILES.items():
    assert path.is_file(), f"必需文件不存在 [{key}]: {path}"

adapter_metadata = {}
for model_name, adapter_dir in ADAPTER_DIRS.items():
    assert adapter_dir.is_dir(), f"{model_name} Adapter 目录不存在: {adapter_dir}"

    config_path = adapter_dir / "adapter_config.json"
    weights_path = adapter_dir / "adapter_model.safetensors"

    assert config_path.is_file(), f"Adapter 配置缺失: {config_path}"
    assert weights_path.is_file(), f"Adapter 权重缺失: {weights_path}"

    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config.get("peft_type", "LORA").upper() == "LORA", (
        f"{model_name} 不是 LoRA Adapter"
    )

    adapter_metadata[model_name] = {
        "path": str(adapter_dir),
        "base_model_name_or_path": config.get("base_model_name_or_path"),
        "peft_type": config.get("peft_type"),
        "r": config.get("r"),
        "lora_alpha": config.get("lora_alpha"),
        "target_modules": config.get("target_modules"),
        "modules_to_save": config.get("modules_to_save"),
    }

print("=" * 72)
print("CallTune Base / QLoRA v1 / v2 / v3 四模型双数据集评估")
print("=" * 72)
print("模型:", MODEL_NAME)
print("GPU:", torch.cuda.get_device_name(0))
print(
    "显存:",
    round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
    "GB",
)
print("Adapter 文件检查: PASS")

# 读取所有训练/验证版本
v0_train = load_jsonl(DATA_FILES["v0_train"])
v0_val = load_jsonl(DATA_FILES["v0_val"])
v11_train = load_jsonl(DATA_FILES["v1_1_train"])
v11_val = load_jsonl(DATA_FILES["v1_1_val"])
v12_train = load_jsonl(DATA_FILES["v1_2_train"])
v12_val = load_jsonl(DATA_FILES["v1_2_val"])

assert len(v0_train) == 160, f"v0 Train 数量异常: {len(v0_train)}"
assert len(v0_val) == 40, f"v0 Val 数量异常: {len(v0_val)}"
assert len(v11_train) == 176, f"v1.1 Train 数量异常: {len(v11_train)}"
assert len(v11_val) == 40, f"v1.1 Val 数量异常: {len(v11_val)}"
assert len(v12_train) == 196, f"v1.2 Train 数量异常: {len(v12_train)}"
assert len(v12_val) == 40, f"v1.2 Val 数量异常: {len(v12_val)}"

for name, train, val in [
    ("v0", v0_train, v0_val),
    ("v1.1", v11_train, v11_val),
    ("v1.2", v12_train, v12_val),
]:
    check_split_isolation(train, val, name)

version_audit = {
    "v0_to_v1_1": check_version_preservation(
        v0_train, v11_train, "v0 Train", "v1.1 Train"
    ),
    "v1_1_to_v1_2": check_version_preservation(
        v11_train, v12_train, "v1.1 Train", "v1.2 Train"
    ),
    "validation_v0_to_v1_1": check_version_preservation(
        v0_val, v11_val, "v0 Val", "v1.1 Val"
    ),
    "validation_v1_1_to_v1_2": check_version_preservation(
        v11_val, v12_val, "v1.1 Val", "v1.2 Val"
    ),
}

assert version_audit["v0_to_v1_1"]["added"] == 16
assert version_audit["v1_1_to_v1_2"]["added"] == 20
assert version_audit["validation_v0_to_v1_1"]["added"] == 0
assert version_audit["validation_v1_1_to_v1_2"]["added"] == 0

# 验证各训练版本的 System Prompt 完全一致
prompt_sources = {
    "v0_train": get_unique_system_prompt(v0_train, "v0 Train"),
    "v0_val": get_unique_system_prompt(v0_val, "v0 Val"),
    "v1_1_train": get_unique_system_prompt(v11_train, "v1.1 Train"),
    "v1_1_val": get_unique_system_prompt(v11_val, "v1.1 Val"),
    "v1_2_train": get_unique_system_prompt(v12_train, "v1.2 Train"),
    "v1_2_val": get_unique_system_prompt(v12_val, "v1.2 Val"),
}

assert len(set(prompt_sources.values())) == 1, (
    "v0 / v1.1 / v1.2 的 Train / Val System Prompt 不一致"
)

SYSTEM_PROMPT = prompt_sources["v0_train"]
prompt_hash = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()

assert prompt_hash.startswith(EXPECTED_PROMPT_HASH_PREFIX), (
    f"System Prompt SHA256 与既有评估协议不一致: {prompt_hash}"
)

print("\n========== 训练数据与 Prompt 检查 ==========")
print("v0 Train / Val:", len(v0_train), "/", len(v0_val))
print("v1.1 Train / Val:", len(v11_train), "/", len(v11_val))
print("v1.2 Train / Val:", len(v12_train), "/", len(v12_val))
print("原始样本保留检查: PASS")
print("验证集保持不变: PASS")
print("Train / Val ID 隔离: PASS")
print("六份数据 System Prompt 一致: PASS")
print("Prompt SHA256:", prompt_hash[:16])

# 读取评估集
datasets = {
    "dev_v2": load_jsonl(DATA_FILES["dev_v2"]),
    "dev_v3": load_jsonl(DATA_FILES["dev_v3"]),
}

for dataset_key, records in datasets.items():
    config = DATASET_CONFIG[dataset_key]
    assert len(records) == sum(config["expected_categories"].values()), (
        f"{dataset_key} 样本总数异常: {len(records)}"
    )

    ids = check_unique_ids(records, dataset_key)
    assert len(ids) == len(records)

    questions = [record["question"] for record in records]
    normalized_questions = [normalize_question(q) for q in questions]
    assert len(set(questions)) == len(questions), (
        f"{dataset_key} 存在完全相同的问题"
    )
    assert len(set(normalized_questions)) == len(normalized_questions), (
        f"{dataset_key} 存在 NFKC 归一化后重复的问题"
    )

    assert all(
        set(record.keys()) == {"id", "category", "question", "expected"}
        for record in records
    ), f"{dataset_key} 顶层 Schema 错误"

    assert all(
        record["id"].startswith(
            "DEV_V2_" if dataset_key == "dev_v2" else "DEV_V3_"
        )
        for record in records
    ), f"{dataset_key} ID 前缀异常"

    category_counts = dict(Counter(
        record["category"] for record in records
    ))
    assert category_counts == config["expected_categories"], (
        f"{dataset_key} 类别分布异常: {category_counts}"
    )

# Dev v2 / Dev v3 的 ID 和问题必须互相隔离
dev2_ids = {record["id"] for record in datasets["dev_v2"]}
dev3_ids = {record["id"] for record in datasets["dev_v3"]}
assert not (dev2_ids & dev3_ids), "Dev v2 / Dev v3 ID 冲突"

dev2_normalized = {
    normalize_question(record["question"])
    for record in datasets["dev_v2"]
}
dev3_normalized = {
    normalize_question(record["question"])
    for record in datasets["dev_v3"]
}
assert not (dev2_normalized & dev3_normalized), (
    "Dev v2 / Dev v3 存在 NFKC 归一化问题重叠"
)

# 所有训练和验证问题作为 Dev 的泄漏参考集合
all_train_val_questions = (
    records_questions(v0_train)
    + records_questions(v0_val)
    + records_questions(v11_train)
    + records_questions(v11_val)
    + records_questions(v12_train)
    + records_questions(v12_val)
)

assert_no_question_leakage(
    datasets["dev_v2"],
    all_train_val_questions,
    "Dev v2 vs all Train/Val",
)
assert_no_question_leakage(
    datasets["dev_v3"],
    all_train_val_questions,
    "Dev v3 vs all Train/Val",
)

# Dev v3 的构建协议还要求与 Dev v1、Dev v2 无文本泄漏
dev1_records = load_jsonl(DATA_FILES["dev_v1"])
assert_no_question_leakage(
    datasets["dev_v3"],
    [record["question"] for record in dev1_records],
    "Dev v3 vs Dev v1",
)
assert_no_question_leakage(
    datasets["dev_v3"],
    [record["question"] for record in datasets["dev_v2"]],
    "Dev v3 vs Dev v2",
)

# 加载工具 Schema
TOOLS = json.loads(DATA_FILES["tools"].read_text(encoding="utf-8"))
TOOL_SCHEMAS = {
    item["name"]: item["parameters"]
    for item in TOOLS
}
assert TOOL_SCHEMAS, "工具 Schema 为空"

print("\n========== 评估数据检查 ==========")
for dataset_key, records in datasets.items():
    counts = dict(Counter(record["category"] for record in records))
    print(
        f"{dataset_key}: {len(records)} 条 | "
        f"类别分布: {counts} | "
        f"SHA256: {sha256_file(DATASET_CONFIG[dataset_key]['path'])[:16]}"
    )
print("Dev v2 / Dev v3 ID 隔离: PASS")
print("Dev v2 / Dev v3 问题隔离: PASS")
print("Dev v2 vs Train/Val 文本泄漏: 0")
print("Dev v3 vs Train/Val/Dev v1/Dev v2 归一化泄漏: 0")

# 创建本次独立输出目录，拒绝覆盖任何历史实验
REPORT_DIR.mkdir(parents=True, exist_ok=True)
RUN_DIR.mkdir(parents=True, exist_ok=False)
for dataset_key in datasets:
    (RECORD_ROOT / dataset_key).mkdir(parents=True, exist_ok=False)


# ============================================================
# 4. Tokenizer 与输出协议
# ============================================================

print("\n========== 加载 Tokenizer ==========")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    local_files_only=True,
)

PAD_TOKEN_ID = tokenizer.eos_token_id
EOS_TOKEN_ID = tokenizer.eos_token_id

assert PAD_TOKEN_ID is not None
assert EOS_TOKEN_ID is not None

print("Tokenizer 加载成功")
print("词表大小:", len(tokenizer))
print("PAD Token:", PAD_TOKEN_ID)
print("EOS Token:", EOS_TOKEN_ID)


def make_input(question):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
        return_dict=True,
    )

    input_ids = encoded["input_ids"].to(DEVICE)
    attention_mask = encoded.get("attention_mask")

    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    else:
        attention_mask = attention_mask.to(DEVICE)

    return input_ids, attention_mask


@torch.inference_mode()
def generate_one(model, question):
    input_ids, attention_mask = make_input(question)

    torch.cuda.synchronize()
    started = time.perf_counter()

    outputs = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        pad_token_id=PAD_TOKEN_ID,
        eos_token_id=EOS_TOKEN_ID,
    )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    generated_ids = outputs[0, input_ids.shape[1]:]
    raw_output = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()

    return raw_output, elapsed


def parse_output(raw_output):
    try:
        parsed = json.loads(raw_output)
        return parsed, True
    except (json.JSONDecodeError, TypeError, ValueError):
        return None, False


def validate_protocol(parsed):
    """沿用原三模型评估脚本的协议检查口径。"""
    if not isinstance(parsed, dict):
        return False

    if set(parsed.keys()) != EXPECTED_KEYS:
        return False

    action = parsed["action"]
    tool = parsed["tool"]
    arguments = parsed["arguments"]
    missing = parsed["missing"]

    if action not in ["call", "clarify", "no_tool"]:
        return False

    if not isinstance(arguments, dict):
        return False

    if not isinstance(missing, list):
        return False

    if not all(isinstance(item, str) for item in missing):
        return False

    if len(missing) != len(set(missing)):
        return False

    if action == "no_tool":
        return tool is None and arguments == {} and missing == []

    if not isinstance(tool, str) or tool not in TOOL_SCHEMAS:
        return False

    schema = TOOL_SCHEMAS[tool]
    properties = set(schema["properties"].keys())
    required = set(schema["required"])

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


def calculate_sample_metrics(parsed, json_valid, expected):
    protocol_valid = validate_protocol(parsed)

    if not isinstance(parsed, dict):
        parsed = {}

    action_correct = parsed.get("action") == expected["action"]
    tool_correct = parsed.get("tool") == expected["tool"]
    argument_correct = parsed.get("arguments") == expected["arguments"]
    missing_correct = parsed.get("missing") == expected["missing"]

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
        "exact_match": exact_match,
    }


# 先确认每条标准答案本身符合当前工具协议，避免错误标签污染评估
for dataset_key, records in datasets.items():
    for record in records:
        expected = record["expected"]
        assert set(expected.keys()) == EXPECTED_KEYS, (
            f"{dataset_key}/{record['id']} expected 字段错误"
        )
        assert validate_protocol(expected), (
            f"{dataset_key}/{record['id']} 标准答案不符合工具协议: {expected}"
        )

        expected_action_by_category = {
            "missing_argument": "clarify",
            "basic_call": "call",
            "unsupported_tool": "no_tool",
        }
        assert expected["action"] == expected_action_by_category[
            record["category"]
        ], f"{dataset_key}/{record['id']} 类别与 action 不匹配"


# ============================================================
# 5. 推理、汇总和保存函数
# ============================================================

def evaluate_model(model, model_name, dataset_key, eval_records):
    print("\n" + "=" * 72)
    print(f"开始评估: {MODEL_LABELS[model_name]} | {dataset_key}")
    print("=" * 72)

    model.eval()
    torch.cuda.reset_peak_memory_stats()

    results = []
    total_start = time.perf_counter()

    for index, item in enumerate(eval_records, 1):
        raw_output, elapsed = generate_one(model, item["question"])
        parsed, json_valid = parse_output(raw_output)

        metrics = calculate_sample_metrics(
            parsed,
            json_valid,
            item["expected"],
        )

        result = {
            "id": item["id"],
            "category": item["category"],
            "question": item["question"],
            "expected": item["expected"],
            "raw_output": raw_output,
            "parsed_output": parsed,
            "json_valid": json_valid,
            "protocol_valid": metrics["protocol_validity"],
            "metrics": metrics,
            "latency_seconds": round(elapsed, 4),
        }
        results.append(result)

        print(
            f"[{MODEL_LABELS[model_name]} "
            f"{index:02d}/{len(eval_records)}] "
            f"{item['id']} | "
            f"JSON={'PASS' if metrics['json_validity'] else 'FAIL'} | "
            f"Protocol={'PASS' if metrics['protocol_validity'] else 'FAIL'} | "
            f"Exact={'PASS' if metrics['exact_match'] else 'FAIL'} | "
            f"{elapsed:.2f}s"
        )

    torch.cuda.synchronize()
    total_elapsed = time.perf_counter() - total_start
    peak_memory = torch.cuda.max_memory_allocated() / 1024**3

    runtime = {
        "total_seconds": round(total_elapsed, 3),
        "average_seconds": round(total_elapsed / len(eval_records), 4),
        "peak_memory_gb": round(peak_memory, 3),
    }
    return results, runtime


def summarize_results(results):
    total = len(results)
    metrics_summary = {}

    for metric in METRIC_NAMES:
        correct = sum(bool(item["metrics"][metric]) for item in results)
        metrics_summary[metric] = {
            "correct": correct,
            "total": total,
            "accuracy": round(correct / total, 6),
        }

    category_summary = {}
    for category in sorted({item["category"] for item in results}):
        subset = [
            item for item in results
            if item["category"] == category
        ]
        category_metrics = {}

        for metric in METRIC_NAMES:
            correct = sum(bool(item["metrics"][metric]) for item in subset)
            category_metrics[metric] = {
                "correct": correct,
                "total": len(subset),
                "accuracy": round(correct / len(subset), 6),
            }

        category_summary[category] = {
            "samples": len(subset),
            "metrics": category_metrics,
        }

    return {
        "samples": total,
        "metrics": metrics_summary,
        "categories": category_summary,
        "total_latency_seconds": round(
            sum(item["latency_seconds"] for item in results), 3
        ),
    }


def save_jsonl(path, records):
    with Path(path).open("w", encoding="utf-8") as f:
        for item in records:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def save_predictions(results, dataset_key, model_name):
    path = (
        RECORD_ROOT
        / dataset_key
        / f"{model_name}_predictions.jsonl"
    )
    save_jsonl(path, results)
    print("逐样本记录:", path)


def build_comparison(summaries):
    comparison = {}

    for metric in METRIC_NAMES:
        accuracies = {
            model_name: summaries[model_name]["metrics"][metric]["accuracy"]
            for model_name in MODEL_ORDER
        }

        comparison[metric] = {
            "accuracies": accuracies,
            "improvement_vs_base_pp": {
                model_name: round(
                    (accuracies[model_name] - accuracies["base"]) * 100,
                    2,
                )
                for model_name in MODEL_ORDER
            },
            "improvement_vs_previous_version_pp": {
                "qlora_v1_vs_base": round(
                    (accuracies["qlora_v1"] - accuracies["base"]) * 100, 2
                ),
                "qlora_v2_vs_v1": round(
                    (accuracies["qlora_v2"] - accuracies["qlora_v1"]) * 100, 2
                ),
                "qlora_v3_vs_v2": round(
                    (accuracies["qlora_v3"] - accuracies["qlora_v2"]) * 100, 2
                ),
            },
        }

    return comparison


def build_transitions(results_by_model):
    result_maps = {
        model_name: {
            item["id"]: item
            for item in results_by_model[model_name]
        }
        for model_name in MODEL_ORDER
    }

    reference_ids = set(result_maps["base"])
    for model_name in MODEL_ORDER[1:]:
        assert set(result_maps[model_name]) == reference_ids, (
            f"{model_name} 评估样本与 Base 不一致"
        )

    transitions = {}
    for metric in METRIC_NAMES:
        transitions[metric] = {}

        for old_name, new_name, label in MODEL_PAIRS:
            improved, regressed, unchanged = [], [], []

            for item_id in sorted(reference_ids):
                old_value = bool(
                    result_maps[old_name][item_id]["metrics"][metric]
                )
                new_value = bool(
                    result_maps[new_name][item_id]["metrics"][metric]
                )

                if not old_value and new_value:
                    improved.append(item_id)
                elif old_value and not new_value:
                    regressed.append(item_id)
                else:
                    unchanged.append(item_id)

            transitions[metric][label] = {
                "improved_count": len(improved),
                "improved_ids": improved,
                "regressed_count": len(regressed),
                "regressed_ids": regressed,
                "unchanged_count": len(unchanged),
                "unchanged_ids": unchanged,
            }

    return transitions


def write_comparison_csv(dataset_key, results_by_model):
    result_maps = {
        model_name: {
            item["id"]: item
            for item in results_by_model[model_name]
        }
        for model_name in MODEL_ORDER
    }

    base_results = results_by_model["base"]
    rows = []

    for base_item in base_results:
        item_id = base_item["id"]
        row = {
            "id": item_id,
            "category": base_item["category"],
            "question": base_item["question"],
            "expected_json": json.dumps(
                base_item["expected"], ensure_ascii=False
            ),
        }

        for model_name in MODEL_ORDER:
            item = result_maps[model_name][item_id]
            row[f"{model_name}_raw"] = item["raw_output"]
            row[f"{model_name}_parsed_json"] = (
                json.dumps(item["parsed_output"], ensure_ascii=False)
                if item["parsed_output"] is not None else ""
            )
            row[f"{model_name}_latency_seconds"] = item["latency_seconds"]

            for metric in METRIC_NAMES:
                row[f"{model_name}_{metric}"] = item["metrics"][metric]

        rows.append(row)

    csv_path = RUN_DIR / f"{dataset_key}_four_model_comparison.csv"
    assert rows, f"{dataset_key} CSV 无数据"

    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return csv_path


# ============================================================
# 6. 加载 NF4 Base Model，执行四模型评估
# ============================================================

print("\n" + "=" * 72)
print("加载 Qwen3-1.7B NF4 Base Model")
print("=" * 72)

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    local_files_only=True,
    quantization_config=quant_config,
    device_map={"": 0},
    dtype=torch.float16,
)
base_model.eval()

print("Base Model 加载成功")
print("4bit 状态:", getattr(base_model, "is_loaded_in_4bit", "Unavailable"))

results_by_dataset = {
    dataset_key: {}
    for dataset_key in datasets
}
runtimes_by_dataset = {
    dataset_key: {}
    for dataset_key in datasets
}

# 必须先完成两个数据集的 Base 评估，再将 Base Model 包装为 PeftModel。
for dataset_key, eval_records in datasets.items():
    results, runtime = evaluate_model(
        base_model,
        "base",
        dataset_key,
        eval_records,
    )
    results_by_dataset[dataset_key]["base"] = results
    runtimes_by_dataset[dataset_key]["base"] = runtime
    save_predictions(results, dataset_key, "base")

# 加载并依次切换三个 Adapter
qlora_model = None

for adapter_name in ["qlora_v1", "qlora_v2", "qlora_v3"]:
    adapter_dir = ADAPTER_DIRS[adapter_name]

    print("\n" + "=" * 72)
    print(f"加载 {MODEL_LABELS[adapter_name]} Adapter")
    print("=" * 72)

    if qlora_model is None:
        qlora_model = PeftModel.from_pretrained(
            base_model,
            adapter_dir,
            adapter_name=adapter_name,
            is_trainable=False,
        )
    else:
        qlora_model.load_adapter(
            adapter_dir,
            adapter_name=adapter_name,
            is_trainable=False,
        )

    qlora_model.set_adapter(adapter_name)
    qlora_model.eval()

    print(f"{MODEL_LABELS[adapter_name]} Adapter 加载成功")
    print("可用 Adapter:", list(qlora_model.peft_config.keys()))
    print("当前 Adapter:", qlora_model.active_adapter)

    for dataset_key, eval_records in datasets.items():
        results, runtime = evaluate_model(
            qlora_model,
            adapter_name,
            dataset_key,
            eval_records,
        )
        results_by_dataset[dataset_key][adapter_name] = results
        runtimes_by_dataset[dataset_key][adapter_name] = runtime
        save_predictions(results, dataset_key, adapter_name)


# ============================================================
# 7. 汇总两个数据集的指标、变化和报告
# ============================================================

dataset_reports = {}
dataset_csv_paths = {}

for dataset_key, eval_records in datasets.items():
    summaries = {
        model_name: summarize_results(
            results_by_dataset[dataset_key][model_name]
        )
        for model_name in MODEL_ORDER
    }

    comparison = build_comparison(summaries)
    transitions = build_transitions(
        results_by_dataset[dataset_key]
    )

    csv_path = write_comparison_csv(
        dataset_key,
        results_by_dataset[dataset_key],
    )
    dataset_csv_paths[dataset_key] = str(csv_path)

    dataset_reports[dataset_key] = {
        "name": DATASET_CONFIG[dataset_key]["name"],
        "role": DATASET_CONFIG[dataset_key]["role"],
        "interpretation": DATASET_CONFIG[dataset_key]["interpretation"],
        "path": str(DATASET_CONFIG[dataset_key]["path"]),
        "sha256": sha256_file(DATASET_CONFIG[dataset_key]["path"]),
        "samples": len(eval_records),
        "categories": dict(Counter(
            item["category"] for item in eval_records
        )),
        "models": summaries,
        "comparison": comparison,
        "sample_transitions": transitions,
        "runtime": runtimes_by_dataset[dataset_key],
        "csv": str(csv_path),
    }


# ============================================================
# 8. 保存完整 JSON 报告
# ============================================================

report = {
    "experiment": "calltune_four_models_dev_v2_dev_v3",
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "run_id": RUN_ID,
    "model": MODEL_NAME,
    "gpu": torch.cuda.get_device_name(0),
    "adapters": adapter_metadata,
    "data_integrity": {
        "v0_train_samples": len(v0_train),
        "v0_val_samples": len(v0_val),
        "v1_1_train_samples": len(v11_train),
        "v1_1_val_samples": len(v11_val),
        "v1_2_train_samples": len(v12_train),
        "v1_2_val_samples": len(v12_val),
        "version_preservation_audit": version_audit,
        "prompt_identical_across_versions": True,
        "prompt_sha256": prompt_hash,
        "dev_v2_ids_unique": True,
        "dev_v3_ids_unique": True,
        "dev_v2_dev_v3_ids_disjoint": True,
        "dev_v2_dev_v3_questions_disjoint_after_nfkc": True,
        "dev_v2_no_normalized_overlap_with_train_val": True,
        "dev_v3_no_normalized_overlap_with_train_val_dev_v1_dev_v2": True,
    },
    "protocol": {
        "system_prompt_source": "data/sft_pilot_v0/train_messages.jsonl",
        "system_prompt_verified_against": [
            "data/sft_pilot_v0/val_messages.jsonl",
            "data/sft_pilot_v1_1/train_messages.jsonl",
            "data/sft_pilot_v1_1/val_messages.jsonl",
            "data/sft_pilot_v1_2/train_messages.jsonl",
            "data/sft_pilot_v1_2/val_messages.jsonl",
        ],
        "system_prompt_sha256": prompt_hash,
        "enable_thinking": False,
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "pad_token_id": PAD_TOKEN_ID,
        "eos_token_id": EOS_TOKEN_ID,
        "quantization": "NF4",
        "double_quant": True,
        "compute_dtype": "float16",
        "evaluation_metrics": METRIC_NAMES,
        "protocol_validation_reused_from": "23_evaluate_dev_v2_three_models.py",
    },
    "evaluation_caveats": [
        (
            "Dev v2 是诊断集，其结果已用于指导 v1.2 数据增强；"
            "不得将 Dev v2 结果表述为独立盲测泛化结果。"
        ),
        (
            "Dev v3 是人工构建的 24 条泛化检查集，已执行精确及 NFKC 归一化泄漏检查；"
            "它不是外部标准基准，结果属于小样本证据。"
        ),
        (
            "四模型使用同一 Base Model、System Prompt、解码配置和评价函数；"
            "Adapter 训练数据版本不同，结果用于观察版本迭代效果。"
        ),
    ],
    "datasets": dataset_reports,
    "output": {
        "run_dir": str(RUN_DIR),
        "summary_json": str(RUN_DIR / "summary.json"),
        "csv_files": dataset_csv_paths,
        "records_dir": str(RECORD_ROOT),
    },
}

REPORT_PATH = RUN_DIR / "summary.json"
REPORT_PATH.write_text(
    json.dumps(report, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)


# ============================================================
# 9. 终端输出
# ============================================================

for dataset_key in datasets:
    dataset_report = dataset_reports[dataset_key]
    summaries = dataset_report["models"]
    comparison = dataset_report["comparison"]

    print("\n\n" + "=" * 108)
    print(
        f"{dataset_key.upper()} | "
        f"{DATASET_CONFIG[dataset_key]['role']} | "
        f"{len(datasets[dataset_key])} samples"
    )
    print("=" * 108)

    header = f"{'Metric':<23}"
    for model_name in MODEL_ORDER:
        header += f"{MODEL_LABELS[model_name]:>14}"
    print(header)
    print("-" * 108)

    for metric in METRIC_NAMES:
        line = f"{metric:<23}"
        for model_name in MODEL_ORDER:
            accuracy = summaries[model_name]["metrics"][metric]["accuracy"]
            line += f"{accuracy * 100:>13.2f}%"
        print(line)

    print("-" * 108)
    print("\n========== 分类 Exact Match ==========")
    all_categories = sorted({
        category
        for model_name in MODEL_ORDER
        for category in summaries[model_name]["categories"]
    })

    for category in all_categories:
        line = f"{category:<23}"
        for model_name in MODEL_ORDER:
            category_metrics = summaries[model_name]["categories"]
            if category in category_metrics:
                item = category_metrics[category]["metrics"]["exact_match"]
                line += f"{item['correct']}/{item['total']} ({item['accuracy'] * 100:.1f}%)".rjust(14)
            else:
                line += "N/A".rjust(14)
        print(line)

    print("\n========== 版本变化：Exact Match ==========")
    for _, _, label in MODEL_PAIRS:
        item = dataset_report["sample_transitions"]["exact_match"][label]
        print(
            f"{label:<15} "
            f"改善 {item['improved_count']:>2} | "
            f"退化 {item['regressed_count']:>2} | "
            f"不变 {item['unchanged_count']:>2}"
        )

    print("\n========== 运行资源 ==========")
    for model_name in MODEL_ORDER:
        runtime = dataset_report["runtime"][model_name]
        print(
            f"{MODEL_LABELS[model_name]:<12} "
            f"总耗时 {runtime['total_seconds']:>8.3f}s | "
            f"平均 {runtime['average_seconds']:>7.4f}s | "
            f"峰值显存 {runtime['peak_memory_gb']:>6.3f} GB"
        )

print("\n" + "=" * 108)
print("CallTune 四模型双数据集评估完成")
print("=" * 108)
print("Base / QLoRA v1 / QLoRA v2 / QLoRA v3: PASS")
print("Dev v2: 12 条（诊断集）")
print("Dev v3: 24 条（人工构建的泛化检查集）")
print("Prompt SHA256:", prompt_hash[:16])
print("数据隔离与泄漏检查: PASS")
print("历史报告覆盖: NO")
print("JSON 报告:", REPORT_PATH)
for dataset_key, csv_path in dataset_csv_paths.items():
    print(f"{dataset_key} CSV:", csv_path)
print("逐样本记录目录:", RECORD_ROOT)
print("实验状态: SUCCESS")
