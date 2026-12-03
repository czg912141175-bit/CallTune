import json
import sys
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "itops"))

from policy_engine import PolicyEngine
from tool_runtime import ToolRuntime

MODEL_PATH = Path(
    r"C:\Users\admin\.cache\huggingface\hub"
    r"\models--Qwen--Qwen3-1.7B"
    r"\snapshots\70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
)

REGISTRY_PATH = ROOT / "docs" / "itops" / "itops_tools_v1.1.json"

def main():

    print("=" * 68)
    print("CALLTUNE QWEN3 TOOL RUNTIME INTEGRATION SMOKE TEST")
    print("=" * 68)

    # --------------------------------------------------
    # 1. Environment
    # --------------------------------------------------

    print("\n[1] ENVIRONMENT")

    print("Transformers:", transformers.__version__)
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.cuda.is_available())

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    # --------------------------------------------------
    # 2. Read registered tool schema
    # --------------------------------------------------

    print("\n[2] LOAD TOOL REGISTRY")

    registry = json.loads(
        REGISTRY_PATH.read_text(encoding="utf-8")
    )

    tool = next(
        item for item in registry["tools"]
        if item["name"] == "search_logs"
    )

    tool_definition = {
        "name": tool["name"],
        "description": tool["description"],
        "parameters": tool["parameters"],
    }

    print("Registry version:", registry["registry_version"])
    print("Selected tool:", tool["name"])

    # --------------------------------------------------
    # 3. Load local model
    # --------------------------------------------------

    print("\n[3] LOAD QWEN3")

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH),
        dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    )

    model.eval()

    print("Model loaded:", True)
    print("Device:", model.device)

    # --------------------------------------------------
    # 4. Construct strict tool-call prompt
    # --------------------------------------------------

    print("\n[4] PREPARE TOOL CALL PROMPT")

    system_prompt = """
你是 CallTune IT 运维助手。

你需要根据用户请求选择可用工具。

如果需要调用工具，必须只输出一个合法 JSON 对象。

JSON 顶层必须且只能包含：
- name
- arguments

name 必须是工具注册表中的工具名称。
arguments 必须是符合工具参数 Schema 的 JSON 对象。

禁止输出 Markdown。
禁止输出解释文字。
禁止输出代码围栏。
禁止增加额外字段。
禁止声称已经执行工具。

本次任务需要调用工具，不要直接回答用户。
"""

    user_prompt = f"""
用户任务：

请检索 Linux 日志中 authentication failure
相关的记录，最多返回 5 条。

可用工具定义：

{json.dumps(tool_definition, ensure_ascii=False)}
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        enable_thinking=False,
    )

    input_length = inputs["input_ids"].shape[1]

    inputs = {
        key: value.to(model.device)
        for key, value in inputs.items()
    }

    print("Input tokens:", input_length)

    # --------------------------------------------------
    # 5. Model inference
    # --------------------------------------------------

    print("\n[5] GENERATE TOOL CALL")

    with torch.inference_mode():

        output_ids = model.generate(
            **inputs,
            max_new_tokens=160,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_ids = output_ids[0, input_length:]

    raw_output = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    ).strip()

    print("\n[RAW MODEL OUTPUT]")
    print(raw_output)

    print("\nGenerated tokens:", len(generated_ids))

    # --------------------------------------------------
    # 6. Initialize actual Policy Engine and Runtime
    # --------------------------------------------------

    print("\n[6] INITIALIZE REAL RUNTIME")

    policy_engine = PolicyEngine()

    runtime = ToolRuntime(
        policy_engine=policy_engine,
        principal_id="local_test_operator",
    )

    print("PolicyEngine:", type(policy_engine).__name__)
    print("ToolRuntime:", type(runtime).__name__)

    # --------------------------------------------------
    # 7. Pass raw model output to Runtime
    # --------------------------------------------------

    print("\n[7] PROCESS MODEL OUTPUT")

    result = runtime.process(raw_output)

    print("\n[RUNTIME RESULT]")

    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        )
    )

    # --------------------------------------------------
    # 8. Acceptance checks
    # --------------------------------------------------

    print("\n[8] ACCEPTANCE CHECKS")

    checks = {
        "model_output_nonempty": bool(raw_output),
        "runtime_result_is_dict": isinstance(result, dict),
        "tool_call_policy_accepted": (
            result.get("status")
            == "policy_allowed_not_executed"
        ),
        "real_tool_not_executed": (
            result.get("executed") is False
        ),
    }

    for name, passed in checks.items():
        print(
            f"[{'PASS' if passed else 'FAIL'}] {name}"
        )

    print("\n" + "=" * 68)

    if not all(checks.values()):
        print("INTEGRATION SMOKE TEST: FAIL")
        return 2

    print("INTEGRATION SMOKE TEST: PASS")
    print("Model: Qwen3-1.7B")
    print("Tool: search_logs")
    print("Runtime: Real PolicyEngine + ToolRuntime")
    print("Real tool execution: NONE")
    print("Network access: NONE")

    print("=" * 68)

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print("\nINTEGRATION ERROR:", type(exc).__name__, str(exc))
        raise
