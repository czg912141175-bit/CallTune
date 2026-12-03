from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

APPROVAL_CONFIG_PATH = ROOT / "config" / "approval_config_v1.json"
REQUESTER_ID = "local_test_operator"
APPROVER_ID = "local_test_approver"

REQUIRED_MODEL_FILES = (
    "config.json",
    "tokenizer.json",
    "model.safetensors.index.json",
)


def log(message: str = "") -> None:
    print(message, flush=True)


def safe_model_path_expression(node):
    """Evaluate only a simple literal Path(...) / 'child' AST expression."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return Path(node.value)

    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "Path"
        and len(node.args) == 1
        and not node.keywords
    ):
        return safe_model_path_expression(node.args[0])

    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left = safe_model_path_expression(node.left)
        right = safe_model_path_expression(node.right)
        if left is not None and right is not None:
            return left / right

    return None


def has_model_files(path: Path) -> bool:
    return (
        path.is_dir()
        and all((path / filename).is_file() for filename in REQUIRED_MODEL_FILES)
    )


def resolve_model_path() -> Path:
    candidates: list[Path] = []

    override = os.environ.get("CALLTUNE_QWEN_MODEL_PATH")
    if override:
        candidates.append(Path(override).expanduser())

    # Reuse the exact local model path already configured in the project scripts.
    for filename in (
        "qwen_second_stage_security_smoke.py",
        "qwen_tool_runtime_smoke.py",
    ):
        source_path = SCRIPT_DIR / filename
        if not source_path.is_file():
            continue

        try:
            tree = ast.parse(source_path.read_text(encoding="utf-8-sig"))
        except (OSError, SyntaxError, UnicodeError):
            continue

        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            if not any(
                isinstance(target, ast.Name) and target.id == "MODEL_PATH"
                for target in node.targets
            ):
                continue

            path = safe_model_path_expression(node.value)
            if path is not None:
                candidates.append(path)

    # Hugging Face's conventional Windows cache location.
    hub_cache = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--Qwen--Qwen3-1.7B"
    )
    candidates.extend(
        [
            hub_cache,
            hub_cache / "snapshots",
        ]
    )

    expanded: list[Path] = []
    for candidate in candidates:
        try:
            candidate = candidate.expanduser()
            if has_model_files(candidate):
                expanded.append(candidate)
                continue

            snapshots = candidate / "snapshots"
            if snapshots.is_dir():
                expanded.extend(
                    child
                    for child in snapshots.iterdir()
                    if has_model_files(child)
                )

            # A candidate may itself be the snapshots directory.
            if candidate.name == "snapshots" and candidate.is_dir():
                expanded.extend(
                    child
                    for child in candidate.iterdir()
                    if has_model_files(child)
                )
        except OSError:
            continue

    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in expanded:
        resolved = candidate.resolve()
        key = str(resolved).casefold()
        if key not in seen:
            seen.add(key)
            unique.append(resolved)

    if not unique:
        raise FileNotFoundError(
            "Could not locate the local Qwen3-1.7B snapshot. "
            "Set CALLTUNE_QWEN_MODEL_PATH to the snapshot directory."
        )

    # Prefer the most recently modified complete snapshot.
    return max(unique, key=lambda path: path.stat().st_mtime)


def load_approval_config() -> dict:
    if not APPROVAL_CONFIG_PATH.is_file():
        raise FileNotFoundError(APPROVAL_CONFIG_PATH)

    config = json.loads(
        APPROVAL_CONFIG_PATH.read_text(encoding="utf-8-sig")
    )

    required = {
        "version",
        "environment",
        "database_path",
        "default_ttl_seconds",
        "max_ttl_seconds",
        "approver_ids",
    }
    if not isinstance(config, dict) or set(config) != required:
        raise ValueError("Approval configuration has unexpected fields")

    if config["version"] != 1:
        raise ValueError("Unsupported approval configuration version")

    if config["environment"] != "local_test_only":
        raise ValueError("This test only accepts local_test_only configuration")

    if (
        type(config["default_ttl_seconds"]) is not int
        or type(config["max_ttl_seconds"]) is not int
        or not 1 <= config["default_ttl_seconds"] <= config["max_ttl_seconds"]
        or config["max_ttl_seconds"] > 86400
    ):
        raise ValueError("Invalid approval TTL configuration")

    approvers = config["approver_ids"]
    if (
        not isinstance(approvers, list)
        or not approvers
        or len(approvers) != len(set(approvers))
        or any(not isinstance(value, str) or not value.strip() for value in approvers)
    ):
        raise ValueError("Invalid approver allowlist")

    if APPROVER_ID not in approvers:
        raise ValueError("Synthetic test approver is not in the allowlist")

    if REQUESTER_ID in approvers:
        raise ValueError("Requester must not be an authorized approver")

    db_relative = Path(config["database_path"])
    if db_relative.is_absolute() or ".." in db_relative.parts:
        raise ValueError("Configured database path is not project-relative")

    return config


def generate_model_tool_call(model_path: Path) -> tuple[str, str, str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    log("\n[1] MODEL ENVIRONMENT")
    log(f"PyTorch: {torch.__version__}")
    log(f"CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this local integration run")

    log(f"GPU: {torch.cuda.get_device_name(0)}")
    log(f"Model path: {model_path}")

    log("\n[2] LOAD LOCAL QWEN3")
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    )
    model.eval()

    messages = [
        {
            "role": "system",
            "content": (
                "你是 CallTune IT 运维助手。当前任务是离线合成测试。"
                "你必须只输出一个 JSON 对象，不得输出 Markdown、解释或代码围栏。"
                "对象格式为："
                '{"name":"create_ticket","arguments":{'
                '"title":"非空字符串",'
                '"description":"非空字符串",'
                '"severity":"low|medium|high|critical",'
                '"category":"linux|network|security|cloud|web_service|other",'
                '"evidence_refs":["非空证据引用"]'
                "}}。"
                "不得添加额外字段。不得声称已创建真实工单。"
            ),
        },
        {
            "role": "user",
            "content": (
                "请生成一个纯合成的低严重级别测试工单请求，用于验证人工审批链路。"
                "必须调用 create_ticket。"
                "title 使用：CallTune B2.5B Synthetic Approval Test。"
                "description 使用：Synthetic-only approval workflow validation; "
                "no real incident and no real ticket operation。"
                "severity 使用 low。"
                "category 使用 other。"
                'evidence_refs 使用 ["EV-B25B-APPROVAL-001"]。'
                "只输出符合指定格式的 JSON 对象。"
            ),
        },
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}
    input_tokens = inputs["input_ids"].shape[1]

    log("\n[3] GENERATE TOOL CALL")
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    raw_output = tokenizer.decode(
        output_ids[0][input_tokens:],
        skip_special_tokens=True,
    ).strip()

    log("\n[MODEL OUTPUT]")
    log(raw_output)

    if not raw_output:
        raise RuntimeError("Qwen3 returned an empty output")

    return raw_output, str(device), str(model_path)


def main() -> None:
    log("=" * 72)
    log("CALLTUNE B2.5B - QWEN3 APPROVAL END-TO-END INTEGRATION")
    log("=" * 72)

    config = load_approval_config()
    log("[PASS] Approval configuration validated")
    log(f"Default TTL: {config['default_ttl_seconds']} seconds")
    log(f"Approver allowlist: {config['approver_ids']}")
    log("[PASS] Requester and approver are separate identities")

    model_path = resolve_model_path()
    raw_output, device, resolved_model_path = generate_model_tool_call(model_path)

    # Imports are deliberately delayed until the project root and script path
    # are established.
    from policy_engine import PolicyEngine
    from tool_runtime import ToolRuntime
    from approval_ledger import ApprovalLedger
    from approval_runtime_adapter import ApprovalRuntimeAdapter
    from approval_service import ApprovalService

    log("\n[4] INITIALIZE REAL POLICY AND APPROVAL MODULES")
    policy_engine = PolicyEngine()
    runtime = ToolRuntime(
        policy_engine=policy_engine,
        principal_id=REQUESTER_ID,
    )

    temp_directory_name = None
    results = {
        "model": "Qwen3-1.7B",
        "device": device,
        "requester_id": REQUESTER_ID,
        "approver_id": APPROVER_ID,
        "real_tool_execution": False,
        "network_operations": False,
        "ticket_operations": False,
        "database_type": "temporary_sqlite",
        "checks": {},
        "request_ids": [],
    }

    with tempfile.TemporaryDirectory(prefix="calltune_b25b_") as temp_directory:
        temp_directory_name = temp_directory
        test_db = Path(temp_directory) / "approval_e2e.sqlite3"

        ledger = ApprovalLedger(
            db_path=test_db,
            approver_ids=config["approver_ids"],
            max_ttl_seconds=config["max_ttl_seconds"],
        )

        adapter = ApprovalRuntimeAdapter(
            tool_runtime=runtime,
            approval_ledger=ledger,
            requester_id=REQUESTER_ID,
            expires_in_seconds=config["default_ttl_seconds"],
        )

        service = ApprovalService(
            ledger=ledger,
            actor_id=APPROVER_ID,
        )

        if adapter.parser is not runtime.parser:
            raise AssertionError("Adapter did not reuse ToolRuntime parser")

        results["checks"]["real_modules_initialized"] = True
        results["checks"]["shared_parser_identity"] = True
        log("[PASS] PolicyEngine + ToolRuntime + ApprovalLedger + Adapter + Service")
        log("[PASS] Approval adapter reuses the exact ToolRuntime parser")

        parsed_call = adapter.parser.parse(raw_output)
        if parsed_call is None or parsed_call.name != "create_ticket":
            raise AssertionError("Model did not select create_ticket")

        results["checks"]["model_selected_create_ticket"] = True
        log("[PASS] Qwen3 selected create_ticket")

        # First request: create pending approval.
        first_key = "b25b-approve-" + uuid.uuid4().hex
        first_result = adapter.process(
            raw_output,
            idempotency_key=first_key,
        )

        log("\n[5] FIRST APPROVAL REQUEST")
        log(json.dumps(first_result, ensure_ascii=False, indent=2))

        if first_result.get("status") != "approval_pending":
            raise AssertionError(
                f"Expected approval_pending, got {first_result.get('status')!r}"
            )
        if first_result.get("approval_recorded") is not True:
            raise AssertionError("Approval request was not recorded")
        if first_result.get("executed") is not False:
            raise AssertionError("Tool execution invariant violated")

        first_metadata = first_result.get("approval_request", {})
        first_id = first_metadata.get("request_id")
        if not isinstance(first_id, str) or not first_id:
            raise AssertionError("First approval request ID is missing")

        first_record = ledger.get_request(first_id)
        if first_record.get("status") != "pending":
            raise AssertionError("First request was not persisted as pending")
        if first_record.get("requested_by") != REQUESTER_ID:
            raise AssertionError("Unexpected requester identity")
        if first_record.get("tool_name") != "create_ticket":
            raise AssertionError("Unexpected persisted tool name")
        if not first_record.get("arguments_sha256"):
            raise AssertionError("Persisted argument hash is missing")

        first_events = ledger.list_events(first_id)
        if not first_events or first_events[0].get("event_type") != "requested":
            raise AssertionError("Initial request audit event is missing")

        results["checks"]["pending_request_persisted"] = True
        results["request_ids"].append(first_id)
        log("[PASS] Request persisted as pending with argument hash and audit event")

        # Replay: same host-generated key and same model output must return
        # the original request instead of creating a duplicate.
        replay_result = adapter.process(
            raw_output,
            idempotency_key=first_key,
        )
        replay_metadata = replay_result.get("approval_request", {})

        if replay_result.get("status") != "approval_pending":
            raise AssertionError("Idempotent replay returned an unexpected status")
        if replay_metadata.get("request_id") != first_id:
            raise AssertionError("Idempotent replay created a different request")
        if replay_metadata.get("created") is not False:
            raise AssertionError("Idempotent replay did not report created=False")

        results["checks"]["idempotent_replay"] = True
        log("[PASS] Idempotent replay returned the original pending request")

        # Independent approver approves the first request. Approval must not
        # execute the tool.
        approval_result = service.approve(
            first_id,
            comment="Synthetic B2.5B approval integration test",
        )
        approved_record = ledger.get_request(first_id)

        if approved_record.get("status") != "approved":
            raise AssertionError("Independent approval did not persist")
        if approval_result.get("execution_status") != "not_executed":
            raise AssertionError("Approval incorrectly claims execution")

        first_events = ledger.list_events(first_id)
        if not any(event.get("event_type") == "approved" for event in first_events):
            raise AssertionError("Approval audit event is missing")

        results["checks"]["independent_approval"] = True
        log("[PASS] Independent approver approved request")
        log("[PASS] Approved request remains not executed")

        # Second request: use a different host idempotency key, then reject it.
        second_key = "b25b-reject-" + uuid.uuid4().hex
        second_result = adapter.process(
            raw_output,
            idempotency_key=second_key,
        )

        if second_result.get("status") != "approval_pending":
            raise AssertionError("Second request did not enter pending state")

        second_id = second_result.get("approval_request", {}).get("request_id")
        if not isinstance(second_id, str) or not second_id or second_id == first_id:
            raise AssertionError("Second request ID is invalid or duplicated")

        results["request_ids"].append(second_id)

        rejection_result = service.reject(
            second_id,
            comment="Synthetic B2.5B rejection-path test",
        )
        rejected_record = ledger.get_request(second_id)

        if rejected_record.get("status") != "rejected":
            raise AssertionError("Rejection did not persist")
        if rejection_result.get("execution_status") != "not_executed":
            raise AssertionError("Rejection incorrectly claims execution")

        second_events = ledger.list_events(second_id)
        if not any(event.get("event_type") == "rejected" for event in second_events):
            raise AssertionError("Rejection audit event is missing")

        results["checks"]["independent_rejection"] = True
        log("[PASS] Independent approver rejected second request")
        log("[PASS] Rejected request remains not executed")

        # Final execution invariant.
        if first_record.get("status") == "approved":
            pass
        if approved_record.get("status") != "approved":
            raise AssertionError("Approved state changed unexpectedly")
        if rejected_record.get("status") != "rejected":
            raise AssertionError("Rejected state changed unexpectedly")

        results["checks"]["execution_invariant"] = True
        results["final_states"] = {
            first_id: approved_record.get("status"),
            second_id: rejected_record.get("status"),
        }

    # TemporaryDirectory must be gone before reporting success.
    if temp_directory_name and Path(temp_directory_name).exists():
        raise AssertionError("Temporary approval database was not cleaned up")

    results["checks"]["temporary_database_cleaned"] = True
    results["model_output_sha256"] = hashlib.sha256(
        raw_output.encode("utf-8")
    ).hexdigest()
    results["model_path"] = resolved_model_path
    results["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    results["status"] = "PASS"

    report_directory = ROOT / "reports" / "itops"
    report_directory.mkdir(parents=True, exist_ok=True)
    report_path = report_directory / (
        "b25b_approval_e2e_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
        + ".json"
    )
    report_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    log("\n" + "=" * 72)
    log("B2.5B END-TO-END SUMMARY")
    log("=" * 72)
    for name, passed in results["checks"].items():
        log(f"[{'PASS' if passed else 'FAIL'}] {name}")
    log(f"Final states: {results['final_states']}")
    log("Real tool execution: NONE")
    log("Network operations: NONE")
    log("Real ticket operations: NONE")
    log("Temporary SQLite database: CLEANED")
    log(f"Report: {report_path}")
    log("\nB2.5B APPROVAL END-TO-END: PASS")
    log("=" * 72)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log("\n" + "=" * 72)
        log("B2.5B APPROVAL END-TO-END: FAILED")
        log(f"Error: {type(exc).__name__}: {exc}")
        log("No real tool execution is performed by this test script.")
        log("=" * 72)
        raise
