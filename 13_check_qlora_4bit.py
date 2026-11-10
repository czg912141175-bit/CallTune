
import os
import importlib.metadata
import torch

# 使用已经下载的本地模型
os.environ["HF_HUB_OFFLINE"] = "1"

import bitsandbytes as bnb
import peft

from transformers import (
    AutoModelForCausalLM,
    BitsAndBytesConfig
)


# ==========================================
# 1. 基础信息
# ==========================================

MODEL_NAME = "Qwen/Qwen3-1.7B"

print("========== CallTune QLoRA 环境检查 ==========")

for package in [
    "torch",
    "transformers",
    "accelerate",
    "peft",
    "bitsandbytes"
]:
    version = importlib.metadata.version(package)
    print(f"{package}: {version}")

assert torch.cuda.is_available(), "CUDA 不可用"

print("\nGPU:", torch.cuda.get_device_name(0))

total_memory = (
    torch.cuda.get_device_properties(0).total_memory
    / 1024**3
)

print("显存容量:", round(total_memory, 2), "GB")


# ==========================================
# 2. 4-bit NF4 量化配置
# ==========================================

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16
)

print("\n========== 量化配置 ==========")
print("4-bit量化:", quant_config.load_in_4bit)
print("量化类型:", quant_config.bnb_4bit_quant_type)
print(
    "Double Quant:",
    quant_config.bnb_4bit_use_double_quant
)
print(
    "计算精度:",
    quant_config.bnb_4bit_compute_dtype
)


# ==========================================
# 3. 实际加载4-bit模型
# ==========================================

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

print("\n正在加载4-bit Qwen3-1.7B...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    local_files_only=True,
    quantization_config=quant_config,
    device_map={"": 0},
    dtype=torch.float16
)

model.eval()

print("\n模型加载成功！")


# ==========================================
# 4. 验证是否真正4-bit量化
# ==========================================

is_4bit = getattr(
    model,
    "is_loaded_in_4bit",
    False
)

linear4bit_count = sum(
    isinstance(module, bnb.nn.Linear4bit)
    for module in model.modules()
)

print("\n========== 量化验证 ==========")
print("is_loaded_in_4bit:", is_4bit)
print("Linear4bit模块数量:", linear4bit_count)

assert is_4bit, "模型未标记为4-bit量化"
assert linear4bit_count > 0, "没有发现4-bit线性层"


# ==========================================
# 5. 显存统计
# ==========================================

allocated = torch.cuda.memory_allocated() / 1024**3
reserved = torch.cuda.memory_reserved() / 1024**3
peak = torch.cuda.max_memory_allocated() / 1024**3

print("\n========== GPU显存 ==========")
print("已分配显存:", round(allocated, 3), "GB")
print("已保留显存:", round(reserved, 3), "GB")
print("峰值已分配显存:", round(peak, 3), "GB")


# ==========================================
# 6. 结果
# ==========================================

print("\n========== 最终结果 ==========")
print("CUDA检查: 通过")
print("bitsandbytes导入: 通过")
print("PEFT导入: 通过")
print("NF4量化模型加载: 通过")
print("Linear4bit模块检查: 通过")

print("\n第15步 QLoRA 量化环境检查完成！")
