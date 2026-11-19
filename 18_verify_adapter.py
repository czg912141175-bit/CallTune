
import json
import torch
from pathlib import Path

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

from peft import PeftModel


# ==========================================
# 1. 路径配置
# ==========================================

ROOT = Path(__file__).resolve().parent

MODEL_NAME = "Qwen/Qwen3-1.7B"

ADAPTER_DIR = (
    ROOT / "checkpoints"
    / "calltune_qlora_pilot_v1"
    / "best_adapter"
)

VAL_FILE = (
    ROOT / "data"
    / "sft_pilot_v0"
    / "val_messages.jsonl"
)

assert torch.cuda.is_available()

assert ADAPTER_DIR.is_dir()
assert VAL_FILE.is_file()

print("========== Adapter Reload Test ==========")
print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 2. 加载 Tokenizer
# ==========================================

print("\n正在加载 Tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    str(ADAPTER_DIR),
    local_files_only=True
)

# 获取 PAD Token ID
pad_id = tokenizer.pad_token_id

# 如果没有定义 PAD Token，则使用 EOS Token
if pad_id is None:
    pad_id = tokenizer.eos_token_id

assert pad_id is not None, "PAD/EOS Token ID 不存在"

print("PAD Token ID:", pad_id)


print("Tokenizer 加载成功")
print("词表大小:", len(tokenizer))


# ==========================================
# 3. 加载一条验证样本
# ==========================================

with VAL_FILE.open("r", encoding="utf-8") as f:
    records = [
        json.loads(line)
        for line in f
        if line.strip()
    ]

sample = records[0]
messages = sample["messages"]

assert len(messages) == 3
assert messages[0]["role"] == "system"
assert messages[1]["role"] == "user"
assert messages[2]["role"] == "assistant"

print("\n测试样本:", sample["id"])
print("样本类别:", sample["category"])



# ==========================================
# 4. 构造输入
# ==========================================

encoded = tokenizer.apply_chat_template(
    messages[:2],
    tokenize=True,
    add_generation_prompt=True,
    enable_thinking=False,
    return_tensors="pt",
    return_dict=True
)

# 从 BatchEncoding 中提取 Tensor
input_ids = encoded["input_ids"].to("cuda:0")

attention_mask = encoded.get("attention_mask")

if attention_mask is None:
    attention_mask = torch.ones_like(input_ids)
else:
    attention_mask = attention_mask.to("cuda:0")

assert isinstance(input_ids, torch.Tensor)
assert isinstance(attention_mask, torch.Tensor)

print("Input IDs Shape:", input_ids.shape)
print("Attention Mask Shape:", attention_mask.shape)
print("输入构造成功")



# ==========================================
# 5. 加载 NF4 基础模型
# ==========================================

print("\n正在加载 Qwen3-1.7B NF4...")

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

print("基础模型加载成功")


# ==========================================
# 6. 定义生成函数
# ==========================================

def generate_answer(model):

    model.eval()

    with torch.inference_mode():

        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=tokenizer.eos_token_id
        )

    generated_ids = outputs[
        0, input_ids.shape[-1]:
    ]

    return tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    )


# ==========================================
# 7. 基础模型推理
# ==========================================

print("\n========== Base Model ==========")

base_answer = generate_answer(base_model)

print(base_answer)


# ==========================================
# 8. 加载训练后的 Adapter
# ==========================================

print("\n正在加载 QLoRA Adapter...")

model = PeftModel.from_pretrained(
    base_model,
    str(ADAPTER_DIR),
    is_trainable=False
)

model.eval()

print("Adapter 加载成功")


# ==========================================
# 9. 微调模型推理
# ==========================================

print("\n========== QLoRA Model ==========")

lora_answer = generate_answer(model)

print(lora_answer)


# ==========================================
# 10. 输出检查
# ==========================================

torch.cuda.synchronize()

print("\n========== 最终检查 ==========")

print("Base 输出长度:", len(base_answer))
print("QLoRA 输出长度:", len(lora_answer))

print(
    "Adapter 推理:",
    "PASS" if lora_answer.strip() else "FAIL"
)

print(
    "GPU:",
    torch.cuda.get_device_name(0)
)

print(
    "当前显存:",
    round(
        torch.cuda.memory_allocated() / 1024**3,
        3
    ),
    "GB"
)

assert lora_answer.strip()

print("\nAdapter Reload Test 完成！")
