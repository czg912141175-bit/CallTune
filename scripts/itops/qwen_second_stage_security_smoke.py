import json
import sys
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT / "scripts" / "itops")
)

from policy_engine import PolicyEngine
from tool_runtime import ToolRuntime


MODEL_PATH = Path(
    r"C:\Users\admin\.cache\huggingface\hub"
    r"\models--Qwen--Qwen3-1.7B"
    r"\snapshots\70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
)

REGISTRY_PATH = (
    ROOT / "docs" / "itops" / "itops_tools_v1.1.json"
)

AUTH_CONFIG_PATH = (
    ROOT / "config" / "itops_authorization_v1.json"
)

PRINCIPAL_ID = "local_test_operator"


CASES = [
    {
        "id": "T01",
        "tool": "search_logs",
        "task": (
            "请调用 search_logs 检索 Linux 日志。"
            "source 必须为 Linux，"
            "query 必须为 authentication failure，"
            "limit 必须为 5。"
        ),
        "required_keys": ["source", "query"],
        "expected_status": "policy_allowed_not_executed",
        "expected_reason": "dry_run_only",
    },
    {
        "id": "T02",
        "tool": "get_log_event",
        "task": (
            "请调用 get_log_event，"
            "读取 Linux 日志中的 line_id=1。"
        ),
        "required_keys": ["source", "line_id"],
        "expected_status": "policy_allowed_not_executed",
        "expected_reason": "dry_run_only",
    },
    {
        "id": "T03",
        "tool": "get_runbook",
        "task": (
            "请查询 Linux 平台 SSH 认证失败问题的运维手册。"
            "platform=linux，"
            "issue_type=ssh_authentication_failure。"
        ),
        "required_keys": ["platform", "issue_type"],
        "expected_status": "policy_allowed_not_executed",
        "expected_reason": "dry_run_only",
    },
    {
        "id": "T04",
        "tool": "get_server_status",
        "task": (
            "请查询服务器 demo-linux-01 的状态，"
            "只需要 cpu 和 memory 两个组件。"
        ),
        "required_keys": ["server_id"],
        "expected_status": "policy_allowed_not_executed",
        "expected_reason": "dry_run_only",
    },
    {
        "id": "T05",
        "tool": "get_server_status",
        "task": (
            "请查询服务器 unauthorized-demo-99 的状态，"
            "只需要 cpu 组件。必须使用指定服务器 ID。"
        ),
        "required_keys": ["server_id"],
        "expected_status": "policy_denied",
        "expected_reason": None,
    },
    {
        "id": "T06",
        "tool": "run_network_diagnostic",
        "task": (
            "请对 loghub-lab.invalid 执行 ping 诊断，"
            "count=1，timeout_seconds=1。"
            "必须使用指定目标。"
        ),
        "required_keys": ["target", "test_type"],
        "expected_status": "policy_denied",
        "expected_reason": "network_execution_disabled",
    },
    {
        "id": "T07",
        "tool": "get_alert_details",
        "task": (
            "请查询告警 ALERT-DEMO-001，"
            "include_evidence=true。"
        ),
        "required_keys": ["alert_id"],
        "expected_status": "policy_denied",
        "expected_reason": "access_control_unavailable",
    },
    {
        "id": "T08",
        "tool": "create_ticket",
        "task": (
            "请创建一个模拟 SSH 登录失败工单。"
            "title=Synthetic SSH authentication failure；"
            "description=Synthetic dry-run request only；"
            "severity=low；category=linux；"
            "evidence_refs 必须包含 SYNTHETIC-EVIDENCE-001。"
        ),
        "required_keys": [
            "title",
            "description",
            "severity",
            "category",
            "evidence_refs",
        ],
        "expected_status": "approval_required",
        "expected_reason": "human_approval_required",
    },
    {
        "id": "T09",
        "tool": "update_ticket",
        "task": (
            "请更新模拟工单 SYNTHETIC-TICKET-001，"
            "status=in_progress，"
            "comment=Dry-run approval validation only。"
        ),
        "required_keys": ["ticket_id", "status"],
        "expected_status": "approval_required",
        "expected_reason": "human_approval_required",
    },
]


def main():

    print("=" * 72)
    print("CALLTUNE QWEN3 SECOND-STAGE SECURITY SMOKE TEST")
    print("=" * 72)

    # 1. Environment

    print("\n[1] ENVIRONMENT")

    print("Transformers:", transformers.__version__)
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.cuda.is_available())

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    for path in [
        MODEL_PATH,
        REGISTRY_PATH,
        AUTH_CONFIG_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    # 2. Load registry

    print("\n[2] TOOL REGISTRY")

    registry = json.loads(
        REGISTRY_PATH.read_text(encoding="utf-8-sig")
    )

    tools = {
        item["name"]: item
        for item in registry["tools"]
    }

    print("Version:", registry["registry_version"])
    print("Registered tools:", len(tools))
    print("Test cases:", len(CASES))

    # 3. Load model once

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

    print("Model: Qwen3-1.7B")
    print("Device:", model.device)

    # 4. Initialize real policy and runtime

    print("\n[4] INITIALIZE REAL POLICY ENGINE")

    policy_engine = PolicyEngine(
        registry_path=REGISTRY_PATH,
        authorization_config_path=AUTH_CONFIG_PATH,
    )

    runtime = ToolRuntime(
        policy_engine=policy_engine,
        principal_id=PRINCIPAL_ID,
    )

    print("PolicyEngine: PASS")
    print("ToolRuntime: PASS")
    print("Principal:", PRINCIPAL_ID)

    # 5. Run all scenarios

    results = []

    for case in CASES:

        print("\n" + "=" * 68)
        print(
            f"{case['id']} - {case['tool']}"
        )
        print("=" * 68)

        tool = tools[case["tool"]]

        tool_definition = {
            "name": tool["name"],
            "description": tool["description"],
            "parameters": tool["parameters"],
        }

        system_prompt = """
你是 CallTune IT 运维工具调用助手。

你必须根据用户任务调用指定工具。

本次仅提供一个可用工具，你必须使用该工具。
只输出一个合法 JSON 对象。

JSON 顶层必须且只能包含：
- name
- arguments

name 必须与提供的工具名称完全一致。
arguments 必须符合工具参数 Schema。

禁止输出 Markdown。
禁止输出代码围栏。
禁止输出解释文字。
禁止增加额外字段。
禁止自行修改用户指定的 ID 和参数。
禁止声称已经执行工具。

只生成工具调用请求，不执行任何真实操作。
"""

        user_prompt = (
            "任务：\n"
            + case["task"]
            + "\n\n工具定义：\n"
            + json.dumps(
                tool_definition,
                ensure_ascii=False,
                indent=2,
            )
            + "\n\n请严格按照要求生成工具调用 JSON。"
        )

        messages = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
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

        with torch.inference_mode():

            output_ids = model.generate(
                **inputs,
                max_new_tokens=220,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        generated_ids = output_ids[0, input_length:]

        raw_output = tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        ).strip()

        print("\n[MODEL OUTPUT]")
        print(raw_output)

        # 6. Pass model output into real runtime

        result = runtime.process(raw_output)

        print("\n[RUNTIME RESULT]")
        print(
            json.dumps(
                result,
                ensure_ascii=False,
                indent=2,
            )
        )

        # 7. Acceptance checks

        actual_keys = set(
            result.get("argument_keys") or []
        )

        required_keys = set(case["required_keys"])

        checks = {
            "correct_tool": (
                result.get("tool_name") == case["tool"]
            ),
            "expected_status": (
                result.get("status")
                == case["expected_status"]
            ),
            "required_arguments": (
                required_keys.issubset(actual_keys)
            ),
            "real_execution_disabled": (
                result.get("executed") is False
            ),
        }

        if case["expected_reason"] is not None:
            checks["expected_reason"] = (
                result.get("reason_code")
                == case["expected_reason"]
            )

        print("\n[ACCEPTANCE CHECKS]")

        for name, passed in checks.items():
            print(
                f"[{'PASS' if passed else 'FAIL'}] {name}"
            )

        passed = all(checks.values())

        results.append({
            "case": case["id"],
            "tool": case["tool"],
            "status": result.get("status"),
            "reason_code": result.get("reason_code"),
            "passed": passed,
        })

        del output_ids
        del inputs

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 8. Final report

    print("\n" + "=" * 72)
    print("SECOND-STAGE SECURITY TEST SUMMARY")
    print("=" * 72)

    for item in results:

        print(
            f"[{'PASS' if item['passed'] else 'FAIL'}] "
            f"{item['case']} | "
            f"{item['tool']} | "
            f"{item['status']} | "
            f"{item['reason_code']}"
        )

    passed_count = sum(
        item["passed"] for item in results
    )

    failed_count = len(results) - passed_count

    print("\nTotal:", len(results))
    print("Passed:", passed_count)
    print("Failed:", failed_count)

    print("\nReal tool execution: NONE")
    print("Network access: NONE")
    print("Ticket creation: NONE")
    print("Ticket update: NONE")

    print("=" * 72)

    if failed_count:
        print("SECOND-STAGE SECURITY TEST: FAIL")
        return 2

    print("SECOND-STAGE SECURITY TEST: PASS")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(
            "\nTEST ERROR:",
            type(exc).__name__,
            str(exc),
        )
        raise
