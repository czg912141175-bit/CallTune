
import os
import json
import time

# 强制离线，使用已经下载的模型
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


MODEL_NAME = "Qwen/Qwen3-1.7B"

print("========== CallTune Function Calling 测试 ==========")

# 1. 加载模型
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

print("模型加载成功:", MODEL_NAME)

# 2. 定义可用工具
tools = [
    {
        "name": "calculator",
        "description": "执行两个数字的数学计算",
        "parameters": {
            "type": "object",
            "properties": {
                "a": {"type": "number"},
                "b": {"type": "number"},
                "operation": {
                    "type": "string",
                    "enum": ["add", "subtract", "multiply", "divide"]
                }
            },
            "required": ["a", "b", "operation"]
        }
    },
    {
        "name": "weather_lookup",
        "description": "查询指定城市的天气",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"}
            },
            "required": ["city"]
        }
    }
]

question = "请帮我计算23乘以17。"

print("\n用户问题:", question)

# 3. 构造Prompt
system_prompt = (
    "你是一个Function Calling助手。\n"
    "你只能从下面提供的工具中选择。\n"
    "工具定义:\n"
    + json.dumps(tools, ensure_ascii=False)
    + "\n请输出一个JSON对象，格式为：\n"
    '{"name":"工具名","arguments":{}}\n'
    "不要执行工具，不要解释，只输出JSON。"
)

messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": question}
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

# 4. 模型推理
print("\n正在生成工具调用...")

start = time.perf_counter()

with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=160,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

torch.cuda.synchronize()
elapsed = time.perf_counter() - start

generated_ids = outputs[0][
    inputs["input_ids"].shape[1]:
]

answer = tokenizer.decode(
    generated_ids,
    skip_special_tokens=True
).strip()

print("\n========== 模型原始输出 ==========")
print(answer)

# 5. 验证结构化输出
print("\n========== 结果检查 ==========")

try:
    data = json.loads(answer)

    print("JSON解析: 成功")

    expected = {
        "name": "calculator",
        "arguments": {
            "a": 23,
            "b": 17,
            "operation": "multiply"
        }
    }

    print("模型输出:", data)
    print("期望输出:", expected)

    correct = data == expected

    print("工具选择与参数完全匹配:", correct)

except (json.JSONDecodeError, TypeError) as e:
    print("JSON解析失败:", str(e))
    print("工具选择与参数完全匹配: False")

# 6. 推理统计
print("\n========== 性能统计 ==========")

print("输入Token:", inputs["input_ids"].shape[1])
print("输出Token:", len(generated_ids))
print("推理耗时:", round(elapsed, 3), "秒")
print(
    "GPU已分配显存:",
    round(torch.cuda.memory_allocated() / 1024**3, 2),
    "GB"
)

print("\n首次Function Calling基线测试结束！")
