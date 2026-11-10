
import os
import importlib.metadata

os.environ["HF_HUB_OFFLINE"] = "1"

import torch

from transformers import (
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

MODEL_NAME = "Qwen/Qwen3-1.7B"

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

print("========== CallTune LoRA 注入检查 ==========")

assert torch.cuda.is_available(), "CUDA不可用"

print("GPU:", torch.cuda.get_device_name(0))

for package in ["torch", "transformers", "peft", "bitsandbytes"]:
    print(
        package,
        importlib.metadata.version(package)
    )


# ==========================================
# 2. 加载 NF4 模型
# ==========================================

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16
)

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

print("\n正在加载4-bit模型...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    local_files_only=True,
    quantization_config=quant_config,
    device_map={"": 0},
    dtype=torch.float16
)

assert getattr(model, "is_loaded_in_4bit", False)

base_memory = torch.cuda.memory_allocated() / 1024**3

print("4-bit模型加载成功")
print("已分配显存:", round(base_memory, 3), "GB")


# ==========================================
# 3. 准备模型用于量化训练
# ==========================================

print("\n正在准备量化训练...")

model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=True,
    gradient_checkpointing_kwargs={
        "use_reentrant": False
    }
)

# 检查冻结状态
base_trainable = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

assert base_trainable == 0, (
    "基础模型仍然存在可训练参数"
)

print("基础模型参数冻结: 通过")


# ==========================================
# 4. 配置并注入 LoRA
# ==========================================

lora_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    target_modules=TARGET_MODULES,
    bias="none",
    task_type="CAUSAL_LM"
)

print("\n正在注入LoRA Adapter...")

model = get_peft_model(
    model,
    lora_config
)

print("LoRA注入成功！")


# ==========================================
# 5. 可训练参数检查
# ==========================================

trainable_params = 0
total_params = 0

unexpected_trainable = []

lora_trainable_names = []

for name, param in model.named_parameters():

    count = param.numel()
    total_params += count

    if param.requires_grad:

        trainable_params += count

        if "lora_" in name:
            lora_trainable_names.append(name)
        else:
            unexpected_trainable.append(name)

assert trainable_params > 0, (
    "没有可训练参数"
)

assert len(lora_trainable_names) > 0, (
    "没有发现可训练的LoRA参数"
)

assert len(unexpected_trainable) == 0, (
    "发现非LoRA可训练参数: "
    + str(unexpected_trainable)
)

print("\n========== 参数统计 ==========")

model.print_trainable_parameters()

print("可训练参数:", f"{trainable_params:,}")
print("统计总参数:", f"{total_params:,}")

print(
    "可训练参数比例:",
    f"{trainable_params / total_params:.4%}"
)

print(
    "可训练LoRA参数张量数量:",
    len(lora_trainable_names)
)

print("\nLoRA参数名称示例:")

for name in lora_trainable_names[:6]:
    print(" ", name)


# ==========================================
# 6. 检查目标模块覆盖情况
# ==========================================

print("\n========== Target Modules 检查 ==========")

for target in TARGET_MODULES:

    matched = [
        name
        for name in lora_trainable_names
        if f".{target}." in name
    ]

    print(
        f"{target}:",
        len(matched),
        "个可训练参数张量"
    )

    assert len(matched) > 0, (
        f"LoRA未覆盖目标模块: {target}"
    )


# ==========================================
# 7. 显存统计
# ==========================================

torch.cuda.synchronize()

allocated = (
    torch.cuda.memory_allocated() / 1024**3
)

reserved = (
    torch.cuda.memory_reserved() / 1024**3
)

peak = (
    torch.cuda.max_memory_allocated() / 1024**3
)

print("\n========== GPU显存 ==========")

print("基础模型显存:", round(base_memory, 3), "GB")
print("注入后已分配:", round(allocated, 3), "GB")
print("已保留显存:", round(reserved, 3), "GB")
print("峰值已分配:", round(peak, 3), "GB")


# ==========================================
# 8. 最终结果
# ==========================================

print("\n========== 最终检查 ==========")

print("4-bit模型加载: 通过")
print("基础模型冻结: 通过")
print("LoRA注入: 通过")
print("可训练参数检查: 通过")
print("七类目标模块检查: 通过")

print("\n第16步 LoRA Adapter 注入检查完成！")
