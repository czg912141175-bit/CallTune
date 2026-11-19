import os
os.environ["HF_HUB_OFFLINE"] = "1"

import json
import csv
import time
import hashlib
import unicodedata
from pathlib import Path
from collections import Counter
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

ADAPTER_V1_DIR = (
    ROOT / "checkpoints"
    / "calltune_qlora_pilot_v1"
    / "best_adapter"
)

ADAPTER_V2_DIR = (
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

TRAIN_V11_FILE = (
    ROOT / "data" / "sft_pilot_v1_1"
    / "train_messages.jsonl"
)

VAL_V11_FILE = (
    ROOT / "data" / "sft_pilot_v1_1"
    / "val_messages.jsonl"
)

TRAIN_V12_FILE = (
    ROOT / "data" / "sft_pilot_v1_2"
    / "train_messages.jsonl"
)

VAL_V12_FILE = (
    ROOT / "data" / "sft_pilot_v1_2"
    / "val_messages.jsonl"
)

DEV_V1_FILE = ROOT / "data" / "eval" / "dev_v1.jsonl"
DEV_V2_FILE = ROOT / "data" / "eval" / "dev_v2_missing_argument.jsonl"

EVAL_FILE = (
    ROOT / "data" / "eval"
    / "dev_v3_generalization.jsonl"
)

TOOLS_FILE = ROOT / "data" / "tools_v1.json"

REPORT_DIR = ROOT / "reports"
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
RUN_DIR = REPORT_DIR / f"eval_dev_v3_three_models_{RUN_ID}"
REPORT_PATH = RUN_DIR / "summary.json"
CSV_PATH = RUN_DIR / "three_model_comparison.csv"
RECORD_DIR = RUN_DIR / "records"

EXPECTED_PROMPT_HASH_PREFIX = "bb642cb4019b2b00"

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

for adapter_dir in [ADAPTER_V1_DIR, ADAPTER_V2_DIR]:
    assert adapter_dir.is_dir(), f"Adapter 不存在: {adapter_dir}"
    assert (adapter_dir / "adapter_config.json").is_file()
    assert (adapter_dir / "adapter_model.safetensors").is_file()

for path in [
    TRAIN_FILE,
    VAL_FILE,
    TRAIN_V11_FILE,
    VAL_V11_FILE,
    TRAIN_V12_FILE,
    VAL_V12_FILE,
    DEV_V1_FILE,
    DEV_V2_FILE,
    EVAL_FILE,
    TOOLS_FILE
]:
    assert path.is_file(), f"文件不存在: {path}"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("CallTune Base / QLoRA v1 / QLoRA v2 三模型评估")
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


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


train_records = load_jsonl(TRAIN_FILE)
val_records = load_jsonl(VAL_FILE)
train_v11_records = load_jsonl(TRAIN_V11_FILE)
val_v11_records = load_jsonl(VAL_V11_FILE)
train_v12_records = load_jsonl(TRAIN_V12_FILE)
val_v12_records = load_jsonl(VAL_V12_FILE)
dev1_records = load_jsonl(DEV_V1_FILE)
dev2_records = load_jsonl(DEV_V2_FILE)
eval_records = load_jsonl(EVAL_FILE)

# 固定数据规模：若数据文件意外变化，立即停止评估。
assert len(train_records) == 160
assert len(val_records) == 40
assert len(train_v11_records) == 176
assert len(val_v11_records) == 40
assert len(train_v12_records) == 196
assert len(val_v12_records) == 40
assert len(dev1_records) == 30
assert len(dev2_records) == 12
assert len(eval_records) == 24

def get_ids(records):
    return {item["id"] for item in records}

dataset_id_sets = {
    "v0_train": get_ids(train_records),
    "v0_val": get_ids(val_records),
    "v1_1_train": get_ids(train_v11_records),
    "v1_1_val": get_ids(val_v11_records),
    "v1_2_train": get_ids(train_v12_records),
    "v1_2_val": get_ids(val_v12_records),
    "dev_v1": get_ids(dev1_records),
    "dev_v2": get_ids(dev2_records),
    "dev_v3": get_ids(eval_records)
}

for name, records in [
    ("v0_train", train_records),
    ("v0_val", val_records),
    ("v1_1_train", train_v11_records),
    ("v1_1_val", val_v11_records),
    ("v1_2_train", train_v12_records),
    ("v1_2_val", val_v12_records),
    ("dev_v1", dev1_records),
    ("dev_v2", dev2_records),
    ("dev_v3", eval_records)
]:
    ids = dataset_id_sets[name]
    assert len(ids) == len(records), f"{name} 存在重复 ID"

# v0/v1.1/v1.2 训练集之间存在版本继承关系，不能彼此要求 ID 不相交；
# 但每个版本自己的 Train/Val 必须隔离，Dev v3 必须与所有历史集合隔离。
assert not (dataset_id_sets["v0_train"] & dataset_id_sets["v0_val"])
assert not (dataset_id_sets["v1_1_train"] & dataset_id_sets["v1_1_val"])
assert not (dataset_id_sets["v1_2_train"] & dataset_id_sets["v1_2_val"])

historical_id_sets = [
    dataset_id_sets[name]
    for name in [
        "v0_train", "v0_val",
        "v1_1_train", "v1_1_val",
        "v1_2_train", "v1_2_val",
        "dev_v1", "dev_v2"
    ]
]
historical_ids = set().union(*historical_id_sets)
eval_ids = dataset_id_sets["dev_v3"]

assert not (eval_ids & historical_ids), (
    f"Dev v3 与历史数据集存在 ID 冲突: {sorted(eval_ids & historical_ids)}"
)
assert all(item_id.startswith("DEV_V3_") for item_id in eval_ids), (
    "Dev v3 ID 前缀异常"
)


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


train_prompt = get_unique_system_prompt(train_records, "v0 Train")
val_prompt = get_unique_system_prompt(val_records, "v0 Val")
train_v11_prompt = get_unique_system_prompt(train_v11_records, "v1.1 Train")
val_v11_prompt = get_unique_system_prompt(val_v11_records, "v1.1 Val")
train_v12_prompt = get_unique_system_prompt(train_v12_records, "v1.2 Train")
val_v12_prompt = get_unique_system_prompt(val_v12_records, "v1.2 Val")

assert train_prompt == val_prompt, "v0 Train 和 Val System Prompt 不一致"
assert train_v11_prompt == val_v11_prompt, "v1.1 Train 和 Val System Prompt 不一致"
assert train_v12_prompt == val_v12_prompt, "v1.2 Train 和 Val System Prompt 不一致"
assert train_prompt == train_v11_prompt == train_v12_prompt, (
    "v0/v1.1/v1.2 System Prompt 不一致"
)

SYSTEM_PROMPT = train_prompt

prompt_hash = hashlib.sha256(
    SYSTEM_PROMPT.encode("utf-8")
).hexdigest()

assert prompt_hash.startswith(EXPECTED_PROMPT_HASH_PREFIX), (
    f"System Prompt 与既有评估协议不一致: {prompt_hash}"
)

print("\n========== Prompt 检查 ==========")
print("v0 Train / Val:", len(train_records), "/", len(val_records))
print("v1.1 Train / Val:", len(train_v11_records), "/", len(val_v11_records))
print("v1.2 Train / Val:", len(train_v12_records), "/", len(val_v12_records))
print("Dev v1 / v2 / v3:", len(dev1_records), "/", len(dev2_records), "/", len(eval_records))
print("三个版本 Train / Val Prompt: PASS")
print("v0 / v1.1 / v1.2 Prompt 一致: PASS")
print("Prompt SHA256:", prompt_hash[:16])


def get_user_questions(records):
    questions = []
    for item in records:
        user_messages = [
            message["content"]
            for message in item["messages"]
            if message["role"] == "user"
        ]
        assert len(user_messages) == 1, (
            f"记录 {item.get('id')} 的 user 消息数量异常"
        )
        questions.append(user_messages[0])
    return questions


def normalize_question(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(char for char in text if char.isalnum())


historical_questions = (
    get_user_questions(train_records)
    + get_user_questions(val_records)
    + get_user_questions(train_v11_records)
    + get_user_questions(val_v11_records)
    + get_user_questions(train_v12_records)
    + get_user_questions(val_v12_records)
    + [item["question"] for item in dev1_records]
    + [item["question"] for item in dev2_records]
)

dev3_questions = [item["question"] for item in eval_records]
dev3_normalized = [normalize_question(question) for question in dev3_questions]
historical_normalized = {
    normalize_question(question)
    for question in historical_questions
}

assert len(set(dev3_questions)) == len(eval_records), (
    "Dev v3 存在完全重复的问题"
)
assert len(set(dev3_normalized)) == len(eval_records), (
    "Dev v3 存在归一化后重复的问题"
)

exact_question_overlap = set(dev3_questions) & set(historical_questions)
normalized_question_overlap = (
    set(dev3_normalized) & historical_normalized
)

assert not exact_question_overlap, (
    f"Dev v3 与历史数据存在完全文本重复: {sorted(exact_question_overlap)}"
)
assert not normalized_question_overlap, (
    "Dev v3 与历史数据存在归一化文本重复"
)

print("Dev v3 ID 与历史数据隔离: PASS")
print("Dev v3 完全文本隔离: PASS")
print("Dev v3 归一化文本隔离: PASS")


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

ALLOWED_CATEGORIES = {
    "missing_argument",
    "basic_call",
    "unsupported_tool"
}

for item in eval_records:

    assert set(item.keys()) == {
        "id",
        "category",
        "question",
        "expected"
    }, f"Dev v3 字段异常: {item.get('id')}"

    expected = item["expected"]
    assert set(expected.keys()) == EXPECTED_KEYS
    assert expected["action"] in ["call", "clarify", "no_tool"]
    assert item["category"] in ALLOWED_CATEGORIES
    assert isinstance(item["question"], str) and item["question"].strip()

    category_action = {
        "missing_argument": "clarify",
        "basic_call": "call",
        "unsupported_tool": "no_tool"
    }
    assert expected["action"] == category_action[item["category"]], (
        f"{item['id']} 类别与标准动作不一致"
    )

    # 标准答案也必须符合工具协议，防止评估集标签本身不合法。
    action = expected["action"]
    tool = expected["tool"]
    arguments = expected["arguments"]
    missing = expected["missing"]

    assert isinstance(arguments, dict)
    assert isinstance(missing, list)
    assert all(isinstance(key, str) for key in missing)
    assert len(missing) == len(set(missing)), (
        f"{item['id']} missing 字段存在重复项"
    )

    if action == "no_tool":
        assert tool is None
        assert arguments == {}
        assert missing == []
    else:
        assert isinstance(tool, str) and tool in TOOL_SCHEMAS
        schema = TOOL_SCHEMAS[tool]
        properties = set(schema["properties"].keys())
        required = set(schema["required"])
        argument_keys = set(arguments.keys())
        missing_keys = set(missing)

        assert argument_keys.issubset(properties), (
            f"{item['id']} 标准答案含未知参数"
        )
        assert missing_keys.issubset(required), (
            f"{item['id']} missing 含非必需参数"
        )
        assert not (argument_keys & missing_keys), (
            f"{item['id']} 参数同时出现在 arguments 和 missing"
        )
        assert missing_keys == required - argument_keys, (
            f"{item['id']} 标准答案 missing 与参数缺失不一致"
        )
        assert (
            (action == "call" and not missing)
            or (action == "clarify" and bool(missing))
        ), f"{item['id']} action 与 missing 不一致"


print("\n========== Dev v3 评估数据 ==========")

categories = dict(Counter(
    item["category"] for item in eval_records
))
actions = dict(Counter(
    item["expected"]["action"] for item in eval_records
))

for category in sorted(categories):
    print(f"{category}: {categories[category]}")

print("动作分布:", actions)
print("总样本:", len(eval_records))

expected_categories = {
    "missing_argument": 12,
    "basic_call": 8,
    "unsupported_tool": 4
}
expected_actions = {
    "clarify": 12,
    "call": 8,
    "no_tool": 4
}

assert categories == expected_categories, (
    f"Dev v3 类别分布异常: {categories}"
)
assert actions == expected_actions, (
    f"Dev v3 动作分布异常: {actions}"
)

print("Dev v3 Train / Val / 历史测试集隔离: PASS")
print("Dev v3 类别分布检查: PASS")
print("Dev v3 标准答案 Schema 检查: PASS")

# 只有全部数据与 Prompt 检查通过后，才创建本次独立输出目录。
RUN_DIR.mkdir(parents=True, exist_ok=False)
RECORD_DIR.mkdir(parents=True, exist_ok=False)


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
# 18. 加载 QLoRA v1 Adapter 并评估
# ============================================================

print("\n" + "=" * 60)
print("加载 QLoRA v1 Adapter")
print("=" * 60)

qlora_model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_V1_DIR,
    adapter_name="qlora_v1",
    is_trainable=False
)

qlora_model.eval()
print("QLoRA v1 Adapter 加载成功")
print("当前 Adapter:", qlora_model.active_adapter)

v1_results, v1_runtime = evaluate_model(
    qlora_model,
    "QLoRA_v1"
)

v1_summary = summarize_results(v1_results)
save_predictions(v1_results, "qlora_v1")


# ============================================================
# 19. 加载 QLoRA v2 Adapter 并评估
# ============================================================

print("\n" + "=" * 60)
print("加载 QLoRA v2 Adapter")
print("=" * 60)

qlora_model.load_adapter(
    ADAPTER_V2_DIR,
    adapter_name="qlora_v2",
    is_trainable=False
)

qlora_model.set_adapter("qlora_v2")
qlora_model.eval()

print("QLoRA v2 Adapter 加载成功")
print("可用 Adapter:", list(qlora_model.peft_config.keys()))
print("当前 Adapter:", qlora_model.active_adapter)

v2_results, v2_runtime = evaluate_model(
    qlora_model,
    "QLoRA_v2"
)

v2_summary = summarize_results(v2_results)
save_predictions(v2_results, "qlora_v2")


# ============================================================
# 20. 三模型对照分析
# ============================================================

summaries = {
    "base": base_summary,
    "qlora_v1": v1_summary,
    "qlora_v2": v2_summary
}

runtimes = {
    "base": base_runtime,
    "qlora_v1": v1_runtime,
    "qlora_v2": v2_runtime
}

comparison = {}

for metric in METRIC_NAMES:
    base_acc = base_summary["metrics"][metric]["accuracy"]
    v1_acc = v1_summary["metrics"][metric]["accuracy"]
    v2_acc = v2_summary["metrics"][metric]["accuracy"]

    comparison[metric] = {
        "base_accuracy": base_acc,
        "qlora_v1_accuracy": v1_acc,
        "qlora_v2_accuracy": v2_acc,
        "v1_vs_base_improvement_pp": round((v1_acc - base_acc) * 100, 2),
        "v2_vs_base_improvement_pp": round((v2_acc - base_acc) * 100, 2),
        "v2_vs_v1_improvement_pp": round((v2_acc - v1_acc) * 100, 2)
    }

category_exact_match_comparison = {}
for category in sorted(categories):
    category_exact_match_comparison[category] = {
        model_name: summaries[model_name]["categories"][category]["metrics"]["exact_match"]
        for model_name in ["base", "qlora_v1", "qlora_v2"]
    }

# 按样本 ID 对齐，统计 Base -> v1、Base -> v2、v1 -> v2 的变化。
result_maps = {
    "base": {item["id"]: item for item in base_results},
    "qlora_v1": {item["id"]: item for item in v1_results},
    "qlora_v2": {item["id"]: item for item in v2_results}
}

assert set(result_maps["base"]) == set(result_maps["qlora_v1"])
assert set(result_maps["base"]) == set(result_maps["qlora_v2"])

transitions = {}
for metric in METRIC_NAMES:
    transitions[metric] = {}
    for old_name, new_name, label in [
        ("base", "qlora_v1", "base_to_v1"),
        ("base", "qlora_v2", "base_to_v2"),
        ("qlora_v1", "qlora_v2", "v1_to_v2")
    ]:
        improved, regressed, unchanged = [], [], []
        for item_id in result_maps["base"]:
            old_value = bool(result_maps[old_name][item_id]["metrics"][metric])
            new_value = bool(result_maps[new_name][item_id]["metrics"][metric])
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
            "unchanged_ids": unchanged
        }


# ============================================================
# 21. 保存最终 JSON 报告
# ============================================================

report = {
    "experiment": "calltune_dev_v3_base_qlora_v1_qlora_v2",
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "run_id": RUN_ID,
    "model": MODEL_NAME,
    "adapters": {
        "qlora_v1": str(ADAPTER_V1_DIR),
        "qlora_v2": str(ADAPTER_V2_DIR)
    },
    "dataset": {
        "name": "dev_v3_generalization",
        "samples": len(eval_records),
        "categories": categories,
        "expected_actions": actions,
        "path": str(EVAL_FILE),
        "sha256": sha256_file(EVAL_FILE)
    },
    "data_integrity": {
        "v0_train_samples": len(train_records),
        "v0_val_samples": len(val_records),
        "v1_1_train_samples": len(train_v11_records),
        "v1_1_val_samples": len(val_v11_records),
        "v1_2_train_samples": len(train_v12_records),
        "v1_2_val_samples": len(val_v12_records),
        "dev_v1_samples": len(dev1_records),
        "dev_v2_samples": len(dev2_records),
        "dev_v3_samples": len(eval_records),
        "v1_2_data_used_for_leakage_audit_only": True,
        "prompt_identical_across_v0_v1_1_v1_2": True,
        "prompt_sha256": prompt_hash,
        "dev_v3_ids_unique": True,
        "dev_v3_ids_disjoint_from_historical_data": True,
        "dev_v3_questions_exactly_disjoint_from_historical_data": True,
        "dev_v3_questions_normalized_disjoint_from_historical_data": True
    },
    "protocol": {
        "system_prompt_source": "data/sft_pilot_v0/train_messages.jsonl",
        "cross_version_prompt_verified_against": [
            "data/sft_pilot_v1_1/train_messages.jsonl",
            "data/sft_pilot_v1_2/train_messages.jsonl"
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
        "protocol_validation_reused_from": "23_evaluate_dev_v2_three_models.py"
    },
    "runtime": {
        "gpu": torch.cuda.get_device_name(0),
        "base": base_runtime,
        "qlora_v1": v1_runtime,
        "qlora_v2": v2_runtime
    },
    "models": summaries,
    "comparison": comparison,
    "category_exact_match_comparison": category_exact_match_comparison,
    "sample_transitions": transitions,
    "output": {
        "run_dir": str(RUN_DIR),
        "csv": str(CSV_PATH),
        "records_dir": str(RECORD_DIR)
    }
}

REPORT_PATH.write_text(
    json.dumps(report, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8"
)


# ============================================================
# 22. 保存 CSV 对照结果
# ============================================================

csv_rows = []

for base_item, v1_item, v2_item in zip(
    base_results,
    v1_results,
    v2_results
):
    assert base_item["id"] == v1_item["id"] == v2_item["id"]

    row = {
        "id": base_item["id"],
        "category": base_item["category"],
        "question": base_item["question"],
        "expected_json": json.dumps(base_item["expected"], ensure_ascii=False)
    }

    model_items = {
        "base": base_item,
        "qlora_v1": v1_item,
        "qlora_v2": v2_item
    }

    for model_name, item in model_items.items():
        row[f"{model_name}_raw"] = item["raw_output"]
        row[f"{model_name}_parsed_json"] = (
            json.dumps(item["parsed_output"], ensure_ascii=False)
            if item["parsed_output"] is not None else ""
        )
        row[f"{model_name}_latency_seconds"] = item["latency_seconds"]

        for metric in METRIC_NAMES:
            row[f"{model_name}_{metric}"] = item["metrics"][metric]

    csv_rows.append(row)

with CSV_PATH.open("w", newline="", encoding="utf-8-sig") as f:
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
print("=" * 100)
print("CallTune Base / QLoRA v1 / QLoRA v2 - Dev v3 Generalization Evaluation")
print("=" * 100)

print(
    f"{'Metric':<23}"
    f"{'Base':>12}"
    f"{'QLoRA v1':>14}"
    f"{'QLoRA v2':>14}"
    f"{'v2-v1':>14}"
)
print("-" * 100)

for metric in METRIC_NAMES:
    item = comparison[metric]
    print(
        f"{metric:<23}"
        f"{item['base_accuracy'] * 100:>11.2f}%"
        f"{item['qlora_v1_accuracy'] * 100:>13.2f}%"
        f"{item['qlora_v2_accuracy'] * 100:>13.2f}%"
        f"{item['v2_vs_v1_improvement_pp']:>+13.2f}pp"
    )

print("-" * 100)

print("\n========== 各类别 Exact Match 专项结果 ==========")
for category in [
    "missing_argument",
    "basic_call",
    "unsupported_tool"
]:
    print(f"\n[{category}]")
    for model_name in ["base", "qlora_v1", "qlora_v2"]:
        focus = summaries[model_name]["categories"][category]["metrics"]["exact_match"]
        print(
            f"  {model_name:<12} Exact Match: "
            f"{focus['correct']}/{focus['total']} "
            f"({focus['accuracy'] * 100:.2f}%)"
        )

print("\n========== v1 -> v2 逐样本变化 ==========")
for metric in [
    "exact_match",
    "action_accuracy",
    "tool_accuracy",
    "argument_accuracy",
    "missing_accuracy"
]:
    item = transitions[metric]["v1_to_v2"]
    print(
        f"{metric:<22}"
        f"改善: {item['improved_count']:>2}  "
        f"退化: {item['regressed_count']:>2}  "
        f"不变: {item['unchanged_count']:>2}"
    )

print("\n========== 运行资源 ==========")
for model_name in ["base", "qlora_v1", "qlora_v2"]:
    runtime = runtimes[model_name]
    print(
        f"{model_name:<12} "
        f"耗时: {runtime['total_seconds']:>8.3f}s  "
        f"平均: {runtime['average_seconds']:>7.4f}s  "
        f"峰值显存: {runtime['peak_memory_gb']:>6.3f} GB"
    )

print("\n========== 输出文件 ==========")
print("JSON 报告:", REPORT_PATH)
print("CSV 报告:", CSV_PATH)
print("逐样本目录:", RECORD_DIR)

print("\n========== 实验完成 ==========")
print("Base Model:", len(base_results), "条")
print("QLoRA v1:", len(v1_results), "条")
print("QLoRA v2:", len(v2_results), "条")
print("Dev v3:", len(eval_records), "条")
print("Prompt 一致性: PASS")
print("ID / 文本 / 归一化隔离: PASS")
print("类别与标准答案检查: PASS")
print("评估样本一致性: PASS")
print("历史报告覆盖: NO")
print("实验状态: SUCCESS")
