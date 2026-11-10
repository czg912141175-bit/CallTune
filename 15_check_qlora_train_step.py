
import os
import json
import math
import time
from pathlib import Path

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
# 1. 基础配置
# ==========================================

ROOT = Path(__file__).resolve().parent

MODEL_NAME = "Qwen/Qwen3-1.7B"

DATA_PATH = (
    ROOT / "data" / "sft_pilot_v0"
    / "train_messages.jsonl"
)

LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05

LEARNING_RATE = 1e-4
MAX_LENGTH = 640

DEVICE = "cuda:0"
IGNORE_INDEX = -100

torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

assert torch.cuda.is_available(), "CUDA 不可用"
assert DATA_PATH.is_file(), f"找不到数据: {DATA_PATH}"

print("========== CallTune QLoRA 训练检查 ==========")
print("GPU:", torch.cuda.get_device_name(0))
print("模型:", MODEL_NAME)


# ==========================================
# 2. 读取一条 SFT 样本
# ==========================================

with DATA_PATH.open("r", encoding="utf-8") as f:
    record = json.loads(f.readline())

messages = record["messages"]

assert [m["role"] for m in messages] == [
    "system", "user", "assistant"
]

print("\n========== 训练样本 ==========")
print("ID:", record["id"])
print("类别:", record["category"])
print("用户:", messages[1]["content"])
print("目标:", messages[2]["content"])


# ==========================================
# 3. Tokenization / Loss Masking
# ==========================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    local_files_only=True
)

prompt_text = tokenizer.apply_chat_template(
    messages[:2],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False
)

answer_text = messages[2]["content"]

assert isinstance(json.loads(answer_text), dict)

prompt_ids = tokenizer.encode(
    prompt_text,
    add_special_tokens=False
)

answer_ids = tokenizer.encode(
    answer_text,
    add_special_tokens=False
)

end_token_id = tokenizer.convert_tokens_to_ids(
    "<|im_end|>"
)

assert tokenizer.convert_ids_to_tokens(
    end_token_id
) == "<|im_end|>"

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

assert labels[len(prompt_ids):] == (
    answer_ids + [end_token_id]
)

supervised_count = sum(
    x != IGNORE_INDEX for x in labels
)

print("\n========== Token 检查 ==========")
print("总 Token:", len(input_ids))
print("Prompt Token:", len(prompt_ids))
print("监督 Token:", supervised_count)
print("最大长度限制:", MAX_LENGTH)


# ==========================================
# 4. 构造 GPU Batch
# ==========================================

batch = {
    "input_ids": torch.tensor(
        [input_ids],
        dtype=torch.long,
        device=DEVICE
    ),
    "attention_mask": torch.ones(
        (1, len(input_ids)),
        dtype=torch.long,
        device=DEVICE
    ),
    "labels": torch.tensor(
        [labels],
        dtype=torch.long,
        device=DEVICE
    )
}

print("Batch Shape:", tuple(
    batch["input_ids"].shape
))


# ==========================================
# 5. 加载 NF4 模型
# ==========================================

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16
)

print("\n正在加载 NF4 模型...")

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
model.train()

trainable_params = [
    p for p in model.parameters()
    if p.requires_grad
]

trainable_count = sum(
    p.numel() for p in trainable_params
)

assert trainable_count > 0

print("\n========== LoRA 检查 ==========")
model.print_trainable_parameters()
print("实际可训练参数:", f"{trainable_count:,}")


# ==========================================
# 7. 创建优化器
# ==========================================

optimizer = torch.optim.AdamW(
    trainable_params,
    lr=LEARNING_RATE
)

optimizer.zero_grad(set_to_none=True)

torch.cuda.synchronize()

memory_before = (
    torch.cuda.memory_allocated() / 1024**3
)

torch.cuda.reset_peak_memory_stats()


# ==========================================
# 8. Forward
# ==========================================

print("\n========== Forward ==========")

start = time.perf_counter()

outputs = model(**batch)

loss = outputs.loss

assert loss is not None

loss_value = float(loss.detach().item())

assert math.isfinite(loss_value), (
    f"Loss 非有限数值: {loss_value}"
)

print("Loss:", round(loss_value, 6))


# ==========================================
# 9. Backward
# ==========================================

print("\n========== Backward ==========")

loss.backward()

grad_count = 0
nonzero_grad_count = 0
grad_norm_squared = 0.0

updated_candidate = None

for name, param in model.named_parameters():

    if not param.requires_grad:
        continue

    if param.grad is None:
        continue

    grad_count += 1

    grad = param.grad.detach()

    assert torch.isfinite(grad).all().item(), (
        f"梯度包含 NaN/Inf: {name}"
    )

    norm = float(
        grad.float().norm().item()
    )

    grad_norm_squared += norm ** 2

    if norm > 0:
        nonzero_grad_count += 1

        if updated_candidate is None:
            updated_candidate = (
                name,
                param
            )

total_grad_norm = math.sqrt(
    grad_norm_squared
)

print("有梯度的参数张量:", grad_count)
print("非零梯度张量:", nonzero_grad_count)
print("梯度全局范数:", round(total_grad_norm, 6))

assert grad_count > 0, "没有计算出梯度"
assert nonzero_grad_count > 0, "梯度全部为零"
assert math.isfinite(total_grad_norm)


# ==========================================
# 10. Optimizer Step
# ==========================================

print("\n========== Optimizer Step ==========")

# 选择一个有非零梯度的 LoRA 参数，
# 验证优化器更新确实发生。

param_name, selected_param = updated_candidate

before_update = (
    selected_param.detach().clone()
)

optimizer.step()

torch.cuda.synchronize()

changed = not torch.equal(
    before_update,
    selected_param.detach()
)

print("检查参数:", param_name)
print("参数是否发生更新:", changed)

assert changed, "优化器没有更新 LoRA 参数"

optimizer.zero_grad(set_to_none=True)


# ==========================================
# 11. 训练时间及显存
# ==========================================

torch.cuda.synchronize()

elapsed = time.perf_counter() - start

memory_after = (
    torch.cuda.memory_allocated() / 1024**3
)

peak_memory = (
    torch.cuda.max_memory_allocated() / 1024**3
)

reserved_memory = (
    torch.cuda.memory_reserved() / 1024**3
)

print("\n========== 性能与显存 ==========")
print("训练前已分配:", round(memory_before, 3), "GB")
print("训练后已分配:", round(memory_after, 3), "GB")
print("Batch 峰值分配:", round(peak_memory, 3), "GB")
print("当前保留显存:", round(reserved_memory, 3), "GB")
print("单步训练耗时:", round(elapsed, 3), "秒")


# ==========================================
# 12. 最终检查
# ==========================================

print("\n========== 最终结果 ==========")

print("SFT 数据读取: 通过")
print("Assistant-only Loss Masking: 通过")
print("NF4 模型加载: 通过")
print("LoRA 注入: 通过")
print("Forward: 通过")
print("Loss 有限性: 通过")
print("Backward: 通过")
print("LoRA 梯度非零: 通过")
print("Optimizer 参数更新: 通过")

print("\n第17步 QLoRA 单 Batch 训练验证完成！")
print("注意：本次不保存模型权重。")
