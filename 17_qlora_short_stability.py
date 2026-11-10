
import os
import json
import math
import time
import logging
import sys
from pathlib import Path
from datetime import datetime, timezone

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training
)

# ====================================
# 1. 配置
# ====================================

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "sft_pilot_v0"
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)

MODEL_NAME = "Qwen/Qwen3-1.7B"
DEVICE = "cuda:0"

LOG_PATH = REPORT_DIR / "qlora_short_stability.log"
REPORT_PATH = REPORT_DIR / "qlora_short_stability_v0.json"

MAX_LENGTH = 640
LEARNING_RATE = 1e-4
IGNORE_INDEX = -100

CATEGORIES = [
    "basic_call",
    "distractor_call",
    "missing_argument",
    "unsupported_tool"
]

# ====================================
# 2. 实时日志
# ====================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(
            LOG_PATH,
            mode="w",
            encoding="utf-8"
        )
    ],
    force=True
)

log = logging.getLogger("calltune")

def gpu_memory():
    torch.cuda.synchronize()
    return round(
        torch.cuda.memory_allocated() / 1024**3,
        3
    )

def read_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f if line.strip()
        ]

def select_samples(records):
    selected = []

    for category in CATEGORIES:
        subset = [
            r for r in records
            if r["category"] == category
        ]

        assert len(subset) >= 2
        selected.extend(subset[:2])

    assert len(selected) == 8
    return selected

# ====================================
# 3. 数据读取
# ====================================

assert torch.cuda.is_available(), "CUDA不可用"

torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

train_records = read_jsonl(
    DATA_DIR / "train_messages.jsonl"
)

val_records = read_jsonl(
    DATA_DIR / "val_messages.jsonl"
)

train_records = select_samples(train_records)
val_records = select_samples(val_records)

log.info("========== QLoRA 短程稳定性测试 ==========")
log.info("模型: %s", MODEL_NAME)
log.info("GPU: %s", torch.cuda.get_device_name(0))
log.info("训练样本: %d", len(train_records))
log.info("验证样本: %d", len(val_records))

# ====================================
# 4. Tokenization
# ====================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    local_files_only=True
)

end_id = tokenizer.convert_tokens_to_ids(
    "<|im_end|>"
)

assert tokenizer.convert_ids_to_tokens(
    end_id
) == "<|im_end|>"

def encode(record):
    messages = record["messages"]

    prompt = tokenizer.apply_chat_template(
        messages[:2],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    answer = messages[2]["content"]

    prompt_ids = tokenizer.encode(
        prompt,
        add_special_tokens=False
    )

    answer_ids = tokenizer.encode(
        answer,
        add_special_tokens=False
    )

    ids = prompt_ids + answer_ids + [end_id]

    labels = (
        [IGNORE_INDEX] * len(prompt_ids)
        + answer_ids
        + [end_id]
    )

    assert len(ids) <= MAX_LENGTH
    assert len(ids) == len(labels)
    assert sum(x != IGNORE_INDEX for x in labels) > 0

    return {
        "id": record["id"],
        "category": record["category"],
        "input_ids": ids,
        "labels": labels,
        "supervised_tokens": len(answer_ids) + 1
    }

train_data = [encode(r) for r in train_records]
val_data = [encode(r) for r in val_records]

def make_batch(sample):
    ids = sample["input_ids"]

    return {
        "input_ids": torch.tensor(
            [ids],
            dtype=torch.long,
            device=DEVICE
        ),
        "attention_mask": torch.ones(
            (1, len(ids)),
            dtype=torch.long,
            device=DEVICE
        ),
        "labels": torch.tensor(
            [sample["labels"]],
            dtype=torch.long,
            device=DEVICE
        )
    }

# ====================================
# 5. 加载 QLoRA
# ====================================

log.info("正在加载 NF4 模型...")

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    local_files_only=True,
    quantization_config=quant_config,
    device_map={"": 0},
    dtype=torch.float16
)

model.config.use_cache = False

model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=True,
    gradient_checkpointing_kwargs={
        "use_reentrant": False
    }
)

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj"
    ],
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)

trainable_params = [
    p for p in model.parameters()
    if p.requires_grad
]

optimizer = torch.optim.AdamW(
    trainable_params,
    lr=LEARNING_RATE
)

log.info("LoRA 加载成功")
log.info("已分配显存: %.3f GB", gpu_memory())

torch.cuda.reset_peak_memory_stats()

# ====================================
# 6. 验证函数
# ====================================

@torch.no_grad()
def evaluate(samples, stage):
    model.eval()

    loss_sum = 0.0
    token_count = 0

    log.info("========== %s ==========", stage)

    for index, sample in enumerate(samples, 1):
        started = time.perf_counter()

        outputs = model(**make_batch(sample))
        torch.cuda.synchronize()

        value = float(outputs.loss.item())
        assert math.isfinite(value)

        n = sample["supervised_tokens"]
        loss_sum += value * n
        token_count += n

        log.info(
            "[%s %d/%d] %s | Loss=%.6f | "
            "耗时=%.2fs | 显存=%.3fGB",
            stage,
            index,
            len(samples),
            sample["id"],
            value,
            time.perf_counter() - started,
            gpu_memory()
        )

    result = loss_sum / token_count
    log.info("%s 平均Loss: %.6f", stage, result)

    return result

# ====================================
# 7. 训练前验证
# ====================================

run_start = time.perf_counter()

initial_val_loss = evaluate(
    val_data,
    "Before"
)

# ====================================
# 8. 一次真实优化器更新
# ====================================

log.info("========== 训练 8 条样本 ==========")

model.train()
optimizer.zero_grad(set_to_none=True)

train_loss_sum = 0.0
train_token_count = 0

for index, sample in enumerate(train_data, 1):
    started = time.perf_counter()

    outputs = model(**make_batch(sample))
    loss = outputs.loss

    value = float(loss.detach().item())
    assert math.isfinite(value)

    n = sample["supervised_tokens"]
    train_loss_sum += value * n
    train_token_count += n

    (loss / len(train_data)).backward()
    torch.cuda.synchronize()

    log.info(
        "[Train %d/%d] %s | Loss=%.6f | "
        "耗时=%.2fs | 显存=%.3fGB",
        index,
        len(train_data),
        sample["id"],
        value,
        time.perf_counter() - started,
        gpu_memory()
    )

grad_norm = torch.nn.utils.clip_grad_norm_(
    trainable_params,
    1.0
)

assert torch.isfinite(grad_norm).item()

optimizer.step()
torch.cuda.synchronize()

optimizer.zero_grad(set_to_none=True)

log.info("Optimizer Step: 1/1 完成")
log.info("梯度范数: %.6f", float(grad_norm))

train_loss = train_loss_sum / train_token_count

# ====================================
# 9. 训练后验证
# ====================================

final_val_loss = evaluate(
    val_data,
    "After"
)

elapsed = time.perf_counter() - run_start

peak_memory = (
    torch.cuda.max_memory_allocated()
    / 1024**3
)

# ====================================
# 10. 报告
# ====================================

report = {
    "experiment": "qlora_short_stability_v0",
    "created_at_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "model": MODEL_NAME,
    "train_samples": len(train_data),
    "val_samples": len(val_data),
    "optimizer_steps": 1,
    "initial_val_loss": initial_val_loss,
    "train_loss": train_loss,
    "final_val_loss": final_val_loss,
    "peak_memory_gb": round(peak_memory, 3),
    "elapsed_seconds": round(elapsed, 3),
    "completed": True
}

REPORT_PATH.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2
    ) + "\n",
    encoding="utf-8"
)

log.info("========== 最终结果 ==========")
log.info("Before Val Loss: %.6f", initial_val_loss)
log.info("Train Loss: %.6f", train_loss)
log.info("After Val Loss: %.6f", final_val_loss)
log.info("峰值显存: %.3f GB", peak_memory)
log.info("耗时: %.2f 秒", elapsed)
log.info("完成状态: SUCCESS")
log.info("报告: %s", REPORT_PATH)
log.info("本次不保存 LoRA 权重")
