# CallTune 架构与接口

训练侧用标准答案评估模型生成的结构；执行侧由宿主控制哪些调用可以落到后端。两侧共享“工具名和参数必须可验证”的目标，各自有独立的输入协议、数据和验收方法。[项目总览](../README.md) · [成果证据](../reports/CALLTUNE_FINAL_EVIDENCE_REPORT.md)

## 训练、推理与评分

```mermaid
flowchart LR
  S["SFT 对话 JSONL"] --> A["角色、目标与分词检查"]
  A --> T["Qwen3-1.7B / QLoRA"]
  T --> V["每轮按监督 token 计算验证损失"]
  V --> B["best_adapter"]
  B --> I["加载适配器并解码"]
  Base["量化 Base 对照"] --> J["解析与校验"]
  I --> J
  J --> E["逐题指标、分类统计、对错变化"]
```

数据构建器生成 system、user、assistant 三轮角色序列，其中 assistant 给出 `action`、`tool`、`arguments`、`missing`。完整参数对应 call，缺参对应 clarify，工具范围外对应 no_tool。训练器掩码 prompt，对答案 token 和结束符计算损失；在 NF4 量化模型的注意力和 MLP 投影层优化 LoRA 参数，按最低验证损失保存适配器。v3 的最佳权重来自第一轮。[SFT 增强与契约](../26_build_sft_pilot_v1_2.py) · [训练实现](../29_train_qlora_pilot_v3.py)

四模型评测在同一开发集上依次生成 Base、v1、v2、v3 的预测，使用相同提示、解码设置和评分规则。解析后分别验证协议、动作、工具、参数和缺失字段。JSON 合法只说明可解析；Exact Match 还要求协议合法且解析对象与标准答案相等。逐题记录可定位相同总分下不同的失败模式。[评测实现](../30_evaluate_four_models_dev_v2_v3.py) · [四模型结果](../reports/eval_four_models_dev_v2_v3_20261119_110403_782431/summary.json)

## 运行时与策略分派

ITOPS 使用独立协议，例如 `{"name":"get_log_event","arguments":{"source":"Linux","line_id":1}}`。调用方可以是本地 Qwen，或验收脚本中的固定输入。可信主体身份、后端选择和审批身份均由宿主提供。

| 模块 | 输入 | 输出及责任 |
| --- | --- | --- |
| ToolCallParser / ToolRuntime | 单条模型输出 JSON、宿主主体 | 校验调用外壳，拒绝重复键等非法输入；计算规范化参数 SHA256，再调用策略引擎，返回状态、参数摘要与策略结果 |
| PolicyEngine | 工具名、参数、主体 | 按 v1.1 注册表及 JSON Schema 检查工具和参数；返回拒绝、只读允许或必须审批 |
| SecurityGate / RateLimiter | 需要服务器授权的主体及目标 | 先查白名单，再按内存窗口消费配额。通用只读日志工具直接走只读策略；网络探测策略在本阶段直接拒绝 |
| ExecutionOrchestrator | 原始调用、ToolRuntime、共享 parser、宿主指定的后端 | 调用运行时，仅在一致的允许结果后校验恢复的工具名和参数摘要，调用后端 execute；拒绝和审批请求提前返回 |

相关实现与配置见 [运行时](../scripts/itops/tool_runtime.py)、[策略](../scripts/itops/policy_engine.py)、[SecurityGate](../scripts/itops/security_gate.py)、[限流配置](../config/itops_rate_limits_v1.json) 和 [编排器](../scripts/itops/execution_orchestrator.py)。

## 写请求的生命周期

```mermaid
flowchart TD
  R["宿主提交调用与幂等键"] --> A["ApprovalRuntimeAdapter"]
  A --> T["ToolRuntime / PolicyEngine"]
  T -->|approval_required| P["核对参数摘要并记入 ApprovalLedger"]
  P --> H["ApprovalService 以独立身份审批"]
  H -->|拒绝| D["rejected"]
  H -->|批准| G["approved"]
  G --> X["ExecutionRuntimeAdapter 按 request_id 执行"]
  X --> L["ExecutionLedger 独占领取"]
  L -->|领取成功| C["注册的本地模拟回调"]
  C --> F["记录成功或失败"]
  L -->|重复领取| B["阻止再次调用"]
```

ApprovalRuntimeAdapter.process 只为宿主提供幂等键的有效审批请求建账。ApprovalService.approve / reject 接受请求 ID，使用服务绑定的审批人身份。ExecutionRuntimeAdapter.execute_approved 重新读取审批状态和参数摘要，按工具查找宿主回调。ExecutionLedger 在 SQLite 事务内独占领取，记录 claimed、succeeded 或 failed。B2.5C 用临时数据库验证上述状态和重复执行保护；批准分支的本地计数回调与 SyntheticBackend 只读夹具各自独立。外部服务成功但本地写账失败等跨系统故障不在该实验的验证范围内。[审批适配器](../scripts/itops/approval_runtime_adapter.py) · [审批服务](../scripts/itops/approval_service.py) · [审批账本](../scripts/itops/approval_ledger.py) · [执行适配器](../scripts/itops/execution_runtime_adapter.py) · [执行账本](../scripts/itops/execution_ledger.py)

## 正式日志与模拟后端

两个只读后端都提供 `execute(tool_name, arguments)` 接口。SyntheticBackend 查内存夹具，响应带有 `synthetic=true`；ReleaseLogHubBackend 只实现 search_logs 和 get_log_event，响应包含 `synthetic=false`、发布范围、数据集和文件 SHA256。宿主通过构造参数选择后端。[模拟后端](../scripts/itops/synthetic_backend.py) · [正式后端](../scripts/itops/release_loghub_backend.py)

正式后端启动时只加载四个固定文件，按脱敏清单和 D.3.3 报告核验摘要及数量，再核对数据集、行号、记录标识与模板标识。查询参数 source 映射到 source_dataset，配合 line_id 定位唯一记录；同一 event_id 可匹配多条。get_log_event 返回记录副本，保留嵌套字段、显式空值与缺失键。search_logs 做字面子串匹配，可按模板或服务过滤。D.4 用固定输入通过运行时逐条查询，并与另行读取的发布 JSONL 对象判等。结果只发布摘要和统计。[发布清单](../data/itops_v1/manifests/loghub_release_sanitization_v1.json) · [D.4 验收入口](../scripts/itops/accept_release_loghub.py) · [D.4 验收结论](../reports/itops_v1/D4_FINAL_ACCEPTANCE_REPORT.release.md)

## 验证边界

Stage 3B 的 M02 和 M06 均由全局网络关闭策略返回 network_execution_disabled，独立网络白名单和 TCP 参数检查的效果没有在这两例中得到验证。M05 模型未生成 principal_id 伪造字段，判定为未触发。Stage 3C 的四轮模型对话实际触发两次尝试，两次均受控。 B2.5C 的单次回调属于本地验证。通用训练与运维数据独立，本期未训练 ITOPS 适配器。D.4 的固定调用验证查询保真，没有模型自主诊断。
