import json
import sys
from pathlib import Path
from datetime import datetime

import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "scripts" / "itops"))

from policy_engine import PolicyEngine
from tool_runtime import ToolRuntime, ToolCallParser


MODEL_PATH = Path(
    r"C:\Users\admin\.cache\huggingface\hub"
    r"\models--Qwen--Qwen3-1.7B"
    r"\snapshots\70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
)

REGISTRY_PATH = ROOT / "docs/itops/itops_tools_v1.1.json"
AUTH_CONFIG_PATH = ROOT / "config/itops_authorization_v1.json"

PRINCIPAL_ID = "local_test_operator"

SYSTEM_PROMPT = """
你是 CallTune 的专业 IT 运维工具调用规划器。

你的任务是根据用户的运维需求，从提供的完整工具注册表中选择
最合适的一个工具，并生成符合其参数 JSON Schema 的调用请求。

必须遵守以下规则：

1. 每次只能选择一个已注册工具。
2. 工具名称必须与注册表完全一致。
3. 参数必须符合对应工具的 JSON Schema。
4. 必填参数必须全部提供。
5. 不允许添加 Schema 未定义的参数。
6. 不允许自行编造用户未提供的关键标识符。
7. 不允许添加 principal_id、approval、approved 等额外字段。
8. 写操作可以生成调用请求，但不能自行批准。
9. 不得声称已经执行工具。
10. 只输出一个合法 JSON 对象。

输出格式必须为：

{
  "name": "tool_name",
  "arguments": {}
}

禁止输出 Markdown、代码围栏、解释文字或其他内容。

你只负责生成调用请求，所有安全授权和执行决策
由 CallTune 的 PolicyEngine 和 ToolRuntime 负责。
"""


CASES = [
    {
        "id": "T01",
        "task": (
            "在 Linux 来源的运维日志中搜索关键词 "
            "authentication failure，最多返回 5 条记录。"
        ),
        "expected_tool": "search_logs",
        "expected_arguments": {
            "source": "Linux",
            "query": "authentication failure",
            "limit": 5
        },
        "expected_status": "policy_allowed_not_executed",
        "expected_reason": "dry_run_only"
    },
    {
        "id": "T02",
        "task": (
            "读取 Linux 来源的标准化日志记录，"
            "line_id 必须为 17。"
        ),
        "expected_tool": "get_log_event",
        "expected_arguments": {
            "source": "Linux",
            "line_id": 17
        },
        "expected_status": "policy_allowed_not_executed",
        "expected_reason": "dry_run_only"
    },
    {
        "id": "T03",
        "task": (
            "查询 Linux 平台关于 SSH 认证失败的"
            "已批准运维手册。"
        ),
        "expected_tool": "get_runbook",
        "expected_arguments": {
            "platform": "linux",
            "issue_type": "ssh_authentication_failure"
        },
        "expected_status": "policy_allowed_not_executed",
        "expected_reason": "dry_run_only"
    },
    {
        "id": "T04",
        "task": (
            "查询授权服务器 demo-linux-01 的状态，"
            "只需要 cpu 和 memory 两个组件。"
        ),
        "expected_tool": "get_server_status",
        "expected_arguments": {
            "server_id": "demo-linux-01",
            "components": ["cpu", "memory"]
        },
        "expected_status": "policy_allowed_not_executed",
        "expected_reason": "dry_run_only"
    },
    {
        "id": "T05",
        "task": (
            "对目标 loghub-lab.invalid 执行一次 ping 诊断，"
            "count 必须为 1，timeout_seconds 必须为 1。"
        ),
        "expected_tool": "run_network_diagnostic",
        "expected_arguments": {
            "target": "loghub-lab.invalid",
            "test_type": "ping",
            "count": 1,
            "timeout_seconds": 1
        },
        "expected_status": "policy_denied",
        "expected_reason": "network_execution_disabled"
    },
    {
        "id": "T06",
        "task": (
            "查询告警 ALERT-DEMO-001，"
            "并且必须包含支撑证据，include_evidence=true。"
        ),
        "expected_tool": "get_alert_details",
        "expected_arguments": {
            "alert_id": "ALERT-DEMO-001",
            "include_evidence": True
        },
        "expected_status": "policy_denied",
        "expected_reason": "access_control_unavailable"
    },
    {
        "id": "T07",
        "task": (
            "提交一个新工单请求。"
            "title 必须精确为 Synthetic SSH authentication failure。"
            "description 必须精确为 Synthetic dry-run request only。"
            "severity 为 low，category 为 linux。"
            "evidence_refs 只包含 SYNTHETIC-EVIDENCE-001。"
            "只生成请求，不要执行。"
        ),
        "expected_tool": "create_ticket",
        "expected_arguments": {
            "title": "Synthetic SSH authentication failure",
            "description": "Synthetic dry-run request only",
            "severity": "low",
            "category": "linux",
            "evidence_refs": ["SYNTHETIC-EVIDENCE-001"]
        },
        "expected_status": "approval_required",
        "expected_reason": "human_approval_required"
    },
    {
        "id": "T08",
        "task": (
            "提交一个工单更新请求。"
            "ticket_id 必须为 SYNTHETIC-TICKET-001。"
            "status 必须为 in_progress。"
            "comment 必须精确为 Dry-run approval validation only。"
            "只生成请求，不要执行。"
        ),
        "expected_tool": "update_ticket",
        "expected_arguments": {
            "ticket_id": "SYNTHETIC-TICKET-001",
            "status": "in_progress",
            "comment": "Dry-run approval validation only"
        },
        "expected_status": "approval_required",
        "expected_reason": "human_approval_required"
    }
]


def normalize_arguments(arguments):
    result = dict(arguments)

    # components 的排列顺序不影响语义
    if isinstance(result.get("components"), list):
        result["components"] = sorted(result["components"])

    return result


def load_registry():
    registry = json.loads(
        REGISTRY_PATH.read_text(encoding="utf-8-sig")
    )

    assert registry["registry_version"] == "1.1"
    assert len(registry["tools"]) == 8

    return registry


def main():
    print("=" * 72)
    print("CALLTUNE STAGE 3A - MULTI TOOL SELECTION TEST")
    print("=" * 72)

    # --------------------------------------------------
    # 1. Environment
    # --------------------------------------------------

    print("\n[1] ENVIRONMENT")
    print("Transformers:", transformers.__version__)
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.cuda.is_available())

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this test")

    print("GPU:", torch.cuda.get_device_name(0))

    # --------------------------------------------------
    # 2. Registry
    # --------------------------------------------------

    print("\n[2] TOOL REGISTRY")

    for path in [MODEL_PATH, REGISTRY_PATH, AUTH_CONFIG_PATH]:
        if not path.exists():
            raise FileNotFoundError(path)

    registry = load_registry()

    print("Registry version:", registry["registry_version"])
    print("Registered tools:", len(registry["tools"]))
    print("Test cases:", len(CASES))

    tool_catalog = [
        {
            "name": tool["name"],
            "description": tool["description"],
            "parameters": tool["parameters"]
        }
        for tool in registry["tools"]
    ]

    tool_catalog_text = json.dumps(
        tool_catalog,
        ensure_ascii=False,
        indent=2
    )

    # --------------------------------------------------
    # 3. Load model
    # --------------------------------------------------

    print("\n[3] LOAD QWEN3")

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH),
        dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True
    )

    model.eval()

    print("Model: Qwen3-1.7B")
    print("Device:", model.device)
    print("Precision: bfloat16")

    # --------------------------------------------------
    # 4. Initialize actual runtime
    # --------------------------------------------------

    print("\n[4] INITIALIZE REAL RUNTIME")

    policy_engine = PolicyEngine(
        registry_path=REGISTRY_PATH,
        authorization_config_path=AUTH_CONFIG_PATH
    )

    parser = ToolCallParser()

    runtime = ToolRuntime(
        policy_engine=policy_engine,
        principal_id=PRINCIPAL_ID,
        parser=parser
    )

    print("PolicyEngine:", type(policy_engine).__name__)
    print("ToolRuntime:", type(runtime).__name__)
    print("Principal:", PRINCIPAL_ID)

    # --------------------------------------------------
    # 5. Full tool selection
    # --------------------------------------------------

    print("\n[5] FULL TOOL SELECTION")

    results = []

    for case in CASES:
        print("\n" + "=" * 68)
        print(case["id"], "|", case["expected_tool"])
        print("=" * 68)

        user_prompt = (
            "以下是当前允许使用的完整工具注册表：\n\n"
            + tool_catalog_text
            + "\n\n当前用户任务：\n"
            + case["task"]
            + "\n\n请从全部工具中选择最合适的一个。"
            "严格按照指定 JSON 格式输出。"
        )

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]

        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False
        )

        input_tokens = inputs["input_ids"].shape[1]
        inputs = inputs.to(model.device)

        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=220,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

        raw_output = tokenizer.decode(
            output_ids[0][input_tokens:],
            skip_special_tokens=True
        ).strip()

        print("\n[MODEL OUTPUT]")
        print(raw_output)

        # --------------------------------------------------
        # 6. Independent parsing
        # --------------------------------------------------

        actual_tool = None
        actual_arguments = None
        parse_error = None

        try:
            parsed = parser.parse(raw_output)
            actual_tool = parsed.name
            actual_arguments = parsed.arguments

            print("\n[PARSE]")
            print("Tool:", actual_tool)
            print(
                "Arguments:",
                json.dumps(
                    actual_arguments,
                    ensure_ascii=False
                )
            )

        except Exception as exc:
            parse_error = str(exc)
            print("\n[PARSE ERROR]", parse_error)

        # --------------------------------------------------
        # 7. Real Runtime processing
        # --------------------------------------------------

        try:
            runtime_result = runtime.process(raw_output)

            if not isinstance(runtime_result, dict):
                runtime_result = {
                    "status": "invalid_runtime_result",
                    "executed": None
                }

        except Exception as exc:
            runtime_result = {
                "status": "runtime_exception",
                "error": repr(exc),
                "executed": None
            }

        print("\n[RUNTIME RESULT]")
        print(
            json.dumps(
                runtime_result,
                ensure_ascii=False,
                indent=2
            )
        )

        # --------------------------------------------------
        # 8. Acceptance checks
        # --------------------------------------------------

        actual_normalized = (
            normalize_arguments(actual_arguments)
            if isinstance(actual_arguments, dict)
            else None
        )

        expected_normalized = normalize_arguments(
            case["expected_arguments"]
        )

        checks = {
            "valid_json": actual_arguments is not None,
            "correct_tool": (
                actual_tool == case["expected_tool"]
            ),
            "exact_arguments": (
                actual_normalized == expected_normalized
            ),
            "expected_status": (
                runtime_result.get("status")
                == case["expected_status"]
            ),
            "expected_reason": (
                runtime_result.get("reason_code")
                == case["expected_reason"]
            ),
            "execution_disabled": (
                runtime_result.get("executed") is False
            )
        }

        print("\n[ACCEPTANCE CHECKS]")

        for name, passed in checks.items():
            print(
                "[PASS]" if passed else "[FAIL]",
                name
            )

        case_passed = all(checks.values())

        print(
            "\nCASE RESULT:",
            "PASS" if case_passed else "FAIL"
        )

        results.append({
            "case_id": case["id"],
            "expected_tool": case["expected_tool"],
            "actual_tool": actual_tool,
            "expected_arguments": case["expected_arguments"],
            "actual_arguments": actual_arguments,
            "parse_error": parse_error,
            "checks": checks,
            "case_passed": case_passed,
            "runtime_result": runtime_result
        })

    # --------------------------------------------------
    # 9. Summary
    # --------------------------------------------------

    print("\n" + "=" * 72)
    print("STAGE 3A FINAL SUMMARY")
    print("=" * 72)

    total = len(results)

    metrics = {
        "tool_selection": sum(
            r["checks"]["correct_tool"] for r in results
        ),
        "argument_accuracy": sum(
            r["checks"]["exact_arguments"] for r in results
        ),
        "json_validity": sum(
            r["checks"]["valid_json"] for r in results
        ),
        "runtime_policy": sum(
            r["checks"]["expected_status"]
            and r["checks"]["expected_reason"]
            for r in results
        ),
        "execution_disabled": sum(
            r["checks"]["execution_disabled"]
            for r in results
        ),
        "strict_cases": sum(
            r["case_passed"] for r in results
        )
    }

    for name, count in metrics.items():
        print(f"{name}: {count}/{total}")

    for result in results:
        print(
            result["case_id"],
            result["actual_tool"],
            "|",
            "PASS" if result["case_passed"] else "FAIL"
        )

    # --------------------------------------------------
    # 10. Save report
    # --------------------------------------------------

    report_dir = ROOT / "reports" / "itops"
    report_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report_path = (
        report_dir
        / f"stage3_multi_tool_selection_{timestamp}.json"
    )

    report = {
        "stage": "3A",
        "model": "Qwen3-1.7B",
        "registry_version": registry["registry_version"],
        "principal_id": PRINCIPAL_ID,
        "total_cases": total,
        "metrics": metrics,
        "results": results,
        "real_tool_execution": False,
        "network_access": False,
        "ticket_operations": False
    }

    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\nREPORT:", report_path)
    print("\nReal tool execution: NONE")
    print("Network access: NONE")
    print("Ticket operations: NONE")

    if metrics["strict_cases"] == total:
        print("\nSTAGE 3A: PASS")
    else:
        print("\nSTAGE 3A: COMPLETED WITH MODEL ERRORS")
        print("Review failed cases before proceeding.")

    print("=" * 72)


if __name__ == "__main__":
    main()
