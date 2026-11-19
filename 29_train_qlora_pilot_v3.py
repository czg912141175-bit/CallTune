
import os
import json
import hashlib
import math
import time
import random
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


# ==========================================
# 1. 实验配置
# ==========================================

ROOT = Path(__file__).resolve().parent

MODEL_NAME = "Qwen/Qwen3-1.7B"

DATA_DIR = ROOT / "data" / "sft_pilot_v1_2"
TRAIN_FILE = DATA_DIR / "train_messages.jsonl"
VAL_FILE = DATA_DIR / "val_messages.jsonl"

SAVE_DIR = (
    ROOT / "checkpoints"
    / "calltune_qlora_pilot_v3"
)
BEST_DIR = SAVE_DIR / "best_adapter"

REPORT_DIR = ROOT / "reports"
REPORT_PATH = REPORT_DIR / "qlora_pilot_v3.json"

SEED = 42
EPOCHS = 2
GRAD_ACCUM_STEPS = 8
LEARNING_RATE = 1e-4
MAX_LENGTH = 640
MAX_GRAD_NORM = 1.0
IGNORE_INDEX = -100

LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05

TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj"
]

DEVICE = "cuda:0"

random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

assert torch.cuda.is_available(), "CUDA不可用"
assert TRAIN_FILE.is_file(), TRAIN_FILE
assert VAL_FILE.is_file(), VAL_FILE

if SAVE_DIR.exists():
    raise FileExistsError(
        f"拒绝覆盖已有 v3 输出目录: {SAVE_DIR}"
    )
if REPORT_PATH.exists():
    raise FileExistsError(
        f"拒绝覆盖已有 v3 实验报告: {REPORT_PATH}"
    )

# 先只创建父目录；真正保存最佳 Adapter 时再创建 v3 专属目录。
# 这样若模型加载或训练预检失败，不会留下空的输出目录阻碍安全重跑。
SAVE_DIR.parent.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("========== CallTune QLoRA Pilot v3 ==========")
print("模型:", MODEL_NAME)
print("GPU:", torch.cuda.get_device_name(0))
print("Epoch:", EPOCHS)
print("梯度累积:", GRAD_ACCUM_STEPS)
print("学习率:", LEARNING_RATE)


# ==========================================
# 2. 加载 Tokenizer
# ==========================================

print("\n正在加载Tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    local_files_only=True
)

end_token_id = tokenizer.convert_tokens_to_ids(
    "<|im_end|>"
)

assert tokenizer.convert_ids_to_tokens(
    end_token_id
) == "<|im_end|>"


# ==========================================
# 3. 加载并编码 SFT 数据
# ==========================================

def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def encode_record(record):

    messages = record["messages"]

    assert [m["role"] for m in messages] == [
        "system", "user", "assistant"
    ]

    prompt_text = tokenizer.apply_chat_template(
        messages[:2],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    answer_text = messages[2]["content"]

    assert isinstance(
        json.loads(answer_text), dict
    )

    prompt_ids = tokenizer.encode(
        prompt_text,
        add_special_tokens=False
    )

    answer_ids = tokenizer.encode(
        answer_text,
        add_special_tokens=False
    )

    input_ids = (
        prompt_ids
        + answer_ids
        + [end_token_id]
    )

    labels = (
        [IGNORE_INDEX] * len(prompt_ids)
        + answer_ids
        + [end_token_id]
    )

    assert len(input_ids) == len(labels)
    assert len(input_ids) <= MAX_LENGTH

    assert all(
        x == IGNORE_INDEX
        for x in labels[:len(prompt_ids)]
    )

    supervised_tokens = sum(
        x != IGNORE_INDEX
        for x in labels
    )

    assert supervised_tokens > 0

    return {
        "id": record["id"],
        "category": record["category"],
        "input_ids": input_ids,
        "labels": labels,
        "supervised_tokens": supervised_tokens
    }


train_records = load_jsonl(TRAIN_FILE)
val_records = load_jsonl(VAL_FILE)

assert len(train_records) == 196
assert len(val_records) == 40

train_ids = [r["id"] for r in train_records]
val_ids = [r["id"] for r in val_records]
assert len(set(train_ids)) == len(train_ids), "Train 存在重复 ID"
assert len(set(val_ids)) == len(val_ids), "Val 存在重复 ID"
assert not (set(train_ids) & set(val_ids)), "Train / Val ID 泄漏"

train_prompts = {r["messages"][0]["content"] for r in train_records}
val_prompts = {r["messages"][0]["content"] for r in val_records}
assert len(train_prompts) == 1, "Train System Prompt 不唯一"
assert len(val_prompts) == 1, "Val System Prompt 不唯一"
assert train_prompts == val_prompts, "Train / Val System Prompt 不一致"

train_data = [
    encode_record(r) for r in train_records
]

val_data = [
    encode_record(r) for r in val_records
]

steps_per_epoch = math.ceil(len(train_data) / GRAD_ACCUM_STEPS)
assert steps_per_epoch == 25, (
    f"Optimizer steps 预期为25，实际为{steps_per_epoch}"
)

print("\n========== 数据检查 ==========")
print("Train:", len(train_data))
print("Val:", len(val_data))
print(
    "最大训练长度:",
    max(len(x["input_ids"]) for x in train_data)
)
print(
    "最大验证长度:",
    max(len(x["input_ids"]) for x in val_data)
)
print("Assistant-only Labels: 通过")


# ==========================================
# 4. GPU Batch
# ==========================================

def make_batch(sample):

    ids = sample["input_ids"]
    labels = sample["labels"]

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
            [labels],
            dtype=torch.long,
            device=DEVICE
        )
    }


# ==========================================
# 5. 加载 NF4 模型
# ==========================================

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16
)

print("\n正在加载NF4模型...")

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


# ==========================================
# 6. 注入 LoRA
# ==========================================

lora_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    target_modules=TARGET_MODULES,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(
    model,
    lora_config
)

print("\n========== LoRA 参数 ==========")
model.print_trainable_parameters()

trainable_params = [
    p for p in model.parameters()
    if p.requires_grad
]

assert len(trainable_params) > 0

optimizer = torch.optim.AdamW(
    trainable_params,
    lr=LEARNING_RATE
)

optimizer.zero_grad(set_to_none=True)

torch.cuda.reset_peak_memory_stats()


# ==========================================
# 7. 验证函数
# ==========================================

@torch.no_grad()
def evaluate(dataset):

    model.eval()

    weighted_loss = 0.0
    total_tokens = 0

    category_stats = {}

    for sample in dataset:

        batch = make_batch(sample)

        outputs = model(**batch)

        loss_value = float(
            outputs.loss.detach().item()
        )

        assert math.isfinite(loss_value), (
            f"验证Loss异常: {sample['id']}"
        )

        n = sample["supervised_tokens"]

        weighted_loss += loss_value * n
        total_tokens += n

        category = sample["category"]

        if category not in category_stats:
            category_stats[category] = {
                "loss_sum": 0.0,
                "tokens": 0,
                "samples": 0
            }

        category_stats[category][
            "loss_sum"
        ] += loss_value * n

        category_stats[category][
            "tokens"
        ] += n

        category_stats[category][
            "samples"
        ] += 1

    overall_loss = weighted_loss / total_tokens

    category_losses = {}

    for category, stats in category_stats.items():
        category_losses[category] = round(
            stats["loss_sum"] / stats["tokens"],
            6
        )

    return {
        "loss": overall_loss,
        "supervised_tokens": total_tokens,
        "category_loss": category_losses
    }


# ==========================================
# 8. 训练前验证
# ==========================================

print("\n========== Epoch 0：训练前 ==========")

torch.cuda.synchronize()
run_start = time.perf_counter()

initial_val = evaluate(val_data)

print("Base Val Loss:", initial_val["loss"])
print(
    "Base Val 分类Loss:",
    initial_val["category_loss"]
)


# ==========================================
# 9. 正式训练
# ==========================================

history = []

best_val_loss = float("inf")
best_epoch = None

global_step = 0

for epoch in range(1, EPOCHS + 1):

    print("\n" + "=" * 55)
    print(f"Epoch {epoch}/{EPOCHS}")
    print("=" * 55)

    model.train()

    # 每轮重新打乱训练数据
    indices = list(range(len(train_data)))

    random.Random(SEED + epoch).shuffle(indices)

    train_loss_sum = 0.0
    train_token_count = 0
    epoch_steps = 0

    optimizer.zero_grad(set_to_none=True)

    for i, sample_index in enumerate(
        indices, start=1
    ):

        sample = train_data[sample_index]
        batch = make_batch(sample)

        outputs = model(**batch)

        loss = outputs.loss

        loss_value = float(
            loss.detach().item()
        )

        assert math.isfinite(loss_value), (
            f"训练Loss异常: {sample['id']}"
        )

        n = sample["supervised_tokens"]

        train_loss_sum += loss_value * n
        train_token_count += n

        # ==========================================
        # 按监督 Token 数进行梯度累积
        # ==========================================

        # 当前累积组的起始位置
        group_start = (
            (i - 1) // GRAD_ACCUM_STEPS
        ) * GRAD_ACCUM_STEPS

        # 当前累积组包含的训练样本索引
        group_indices = indices[
            group_start:group_start + GRAD_ACCUM_STEPS
        ]

        # 当前累积组的监督 Token 总数
        group_token_count = sum(
            train_data[j]["supervised_tokens"]
            for j in group_indices
        )

        assert group_token_count > 0

        # 按监督 Token 数加权
        scaled_loss = loss * (
            n / group_token_count
        )

        scaled_loss.backward()

        if (
            i % GRAD_ACCUM_STEPS == 0
            or i == len(indices)
        ):

            grad_norm = (
                torch.nn.utils.clip_grad_norm_(
                    trainable_params,
                    MAX_GRAD_NORM
                )
            )

            assert torch.isfinite(
                grad_norm
            ).item(), "梯度范数出现NaN/Inf"

            optimizer.step()
            optimizer.zero_grad(
                set_to_none=True
            )

            global_step += 1
            epoch_steps += 1

            if epoch_steps % 5 == 0:
                print(
                    f"Optimizer Step "
                    f"{epoch_steps}/"
                    f"{steps_per_epoch}"
                )

    assert epoch_steps == steps_per_epoch, (
        f"Epoch {epoch} 更新次数异常: "
        f"{epoch_steps} != {steps_per_epoch}"
    )

    train_loss = (
        train_loss_sum / train_token_count
    )

    # 每个Epoch结束后验证
    val_result = evaluate(val_data)

    val_loss = val_result["loss"]

    print("\nEpoch结果:")
    print(
        "Train Loss:",
        round(train_loss, 6)
    )
    print("Val Loss:", val_loss)
    print(
        "Val分类Loss:",
        val_result["category_loss"]
    )

    improved = val_loss < best_val_loss

    if improved:

        best_val_loss = val_loss
        best_epoch = epoch

        BEST_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        model.save_pretrained(
            BEST_DIR,
            safe_serialization=True
        )

        tokenizer.save_pretrained(
            BEST_DIR
        )

        print(
            "已保存当前最佳LoRA Adapter:",
            BEST_DIR
        )

    else:
        print("本轮Val未优于已保存Checkpoint")

    history.append({
        "epoch": epoch,
        "optimizer_steps": epoch_steps,
        "train_loss": round(train_loss, 6),
        "val_loss": val_loss,
        "category_val_loss": val_result[
            "category_loss"
        ],
        "saved_as_best": improved
    })


# ==========================================
# 10. 训练报告
# ==========================================

torch.cuda.synchronize()

elapsed = time.perf_counter() - run_start

peak_memory = (
    torch.cuda.max_memory_allocated()
    / 1024**3
)

report = {
    "experiment": "calltune_qlora_pilot_v3",
    "model": MODEL_NAME,
    "created_at_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "seed": SEED,
    "config": {
        "epochs": EPOCHS,
        "micro_batch_size": 1,
        "gradient_accumulation_steps": (
            GRAD_ACCUM_STEPS
        ),
        "learning_rate": LEARNING_RATE,
        "max_length": MAX_LENGTH,
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "target_modules": TARGET_MODULES,
        "quantization": "NF4",
        "double_quant": True,
        "compute_dtype": "float16",
        "optimizer": "AdamW",
        "max_grad_norm": MAX_GRAD_NORM
    },
    "dataset": {
        "name": "sft_pilot_v1_2",
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "train_sha256": hashlib.sha256(TRAIN_FILE.read_bytes()).hexdigest(),
        "val_sha256": hashlib.sha256(VAL_FILE.read_bytes()).hexdigest(),
        "system_prompt_sha256": hashlib.sha256(
            next(iter(train_prompts)).encode("utf-8")
        ).hexdigest(),
        "optimizer_steps_per_epoch": steps_per_epoch,
        "final_accumulation_group_size": len(train_data) % GRAD_ACCUM_STEPS
    },
    "train_samples": len(train_data),
    "val_samples": len(val_data),
    "initial_val": initial_val,
    "history": history,
    "best_epoch": best_epoch,
    "best_val_loss": best_val_loss,
    "best_adapter_path": str(BEST_DIR),
    "total_optimizer_steps": global_step,
    "elapsed_seconds": round(elapsed, 3),
    "peak_memory_gb": round(
        peak_memory, 3
    )
}

assert best_epoch is not None, "训练结束但没有保存最佳 Adapter"
assert global_step == EPOCHS * steps_per_epoch, (
    f"总 Optimizer 更新次数异常: {global_step}"
)
assert (BEST_DIR / "adapter_config.json").is_file()
assert (BEST_DIR / "adapter_model.safetensors").is_file()

REPORT_PATH.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2
    ) + "\n",
    encoding="utf-8"
)


# ==========================================
# 11. 输出最终汇总
# ==========================================

print("\n" + "=" * 55)
print("CallTune QLoRA Pilot 训练汇总")
print("=" * 55)

print(
    "训练前Val Loss:",
    initial_val["loss"]
)

for item in history:
    print(
        f"Epoch {item['epoch']}: "
        f"Train={item['train_loss']:.6f}, "
        f"Val={item['val_loss']:.6f}"
    )

print("最佳Epoch:", best_epoch)
print("最佳Val Loss:", best_val_loss)
print("Optimizer总更新次数:", global_step)
print("训练峰值显存:", round(peak_memory, 3), "GB")
print("总耗时:", round(elapsed, 3), "秒")

print("\n最佳Adapter:", BEST_DIR)
print("实验报告:", REPORT_PATH)

print("\n第29步 QLoRA v3 训练完成！")