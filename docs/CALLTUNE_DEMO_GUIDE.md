# CallTune 面试演示指南

以下三个场景均从仓库根目录用 PowerShell 展示。先用已归档结果回答“测了什么”，再打开对应代码说明“怎样测”。前两个场景的历史模型结果可离线查看；只有明确标为复现的入口才需要重新计算。[项目首页](../README.md)

## Demo 1 · 同一开发集上的微调取舍

**目的与输入。** 比较同一份人工 dev_v3 上 Base、QLoRA v2 和 v3 的输出。以样例 DEV_V3_U01 为例，用户给出了数值与目标单位，省略源单位。期望动作为 clarify，missing 中应包含 from_unit。下面按键读取真实记录，无需加载模型。

```powershell
$run = 'reports/eval_four_models_dev_v2_v3_20261119_110403_782431'
$summary = Get-Content -Encoding UTF8 -Raw "$run/summary.json" | ConvertFrom-Json
$summary.datasets.dev_v3.models.PSObject.Properties | ForEach-Object {
    $m = $_.Value.metrics
    [pscustomobject]@{Model=$_.Name; N=$m.exact_match.total; Exact=$m.exact_match.correct; Protocol=$m.protocol_validity.correct; Action=$m.action_accuracy.correct}
} | Format-Table -AutoSize
Get-Content -Encoding UTF8 "$run/records/dev_v3/qlora_v2_predictions.jsonl" | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object id -eq 'DEV_V3_U01' | Select-Object id,expected,parsed_output | ConvertTo-Json -Depth 6
```

**预期输出与讲解。** Base、v2、v3 的 Exact 分别为 9、17、17，分母均为 24。v2 在示例中补入源单位，同时输出 clarify 和空的 missing，协议检查失败。v3 在 dev_v3 上有 24 个协议合法输出，但 Action 正确数由 v2 的 22 降至 19。用这一题说明参数结构、动作选择和整题正确率是不同的指标。

**能力与限制。** 展示可复现的多版本对照、错误归因和 checkpoint 选择。该开发集规模小，未做多种子显著性检验。若需重算，四模型脚本依赖 CUDA、本地基础模型及三个适配器，详见首页的可选复现入口。[训练源码](../29_train_qlora_pilot_v3.py) · [评分源码](../30_evaluate_four_models_dev_v2_v3.py) · [既有评测](../reports/eval_four_models_dev_v2_v3_20261119_110403_782431/summary.json)

## Demo 2 · 模型选工具，宿主审批和执行

**目的与输入。** 先展示八工具评测的一条真实输入，例如 T01 要求在 Linux 中搜索 authentication failure，最多返回 5 条。再切换到写请求，观察独立审批人、执行账本和回调次数。B2.5C 的离线测试输入示例来自固定夹具：

```json
{"name":"create_ticket","arguments":{"title":"Synthetic B2.5C integration test","description":"Synthetic-only validation; no real incident and no external ticket operation","severity":"low","category":"other","evidence_refs":["EV-B25C-SYNTHETIC-001"]}}
```

```powershell
$selection = Get-Content -Raw -Encoding UTF8 reports/itops/stage3_multi_tool_selection_20261123_114346.json | ConvertFrom-Json
$selection.results | Format-Table case_id,actual_tool,case_passed -AutoSize
$approval = Get-Content -Raw -Encoding UTF8 reports/itops/b25c_qwen_approval_execution_20261124_161439.release.json | ConvertFrom-Json
$approval | Format-List status,synthetic_executor_calls
$approval.checks | Format-List
python -m unittest discover -s tests -p test_stage3d_b25c_approval_execution_e2e.py -v
```

**预期输出与讲解。** 八个用例的 case_passed 均为 True。历史 B2.5C 报告显示 PASS、11 个检查为真、模拟回调 1 次。现场 unittest 独立运行 7 个确定性测试，预期 OK；它覆盖 pending 与 rejected 拒绝执行、批准后成功、重放不二次调用，以及参数摘要不一致等分支。B2.5B 另有同一幂等键重复提交的验证，可用于解释“重复申请”和“重复执行”的区别。

Stage 3B 的 M02 和 M06 均由全局网络关闭策略返回 network_execution_disabled，独立网络白名单和 TCP 参数检查的效果没有在这两例中得到验证。M05 模型未生成 principal_id 伪造字段，判定为未触发。Stage 3C 的四轮模型对话实际触发两次尝试，两次均受控。

**能力与限制。** 展示策略判定、可信身份、审批与执行账本分离、失败封闭和去重。模型决策来自历史真实推理，现场测试使用固定 JSON 和临时 SQLite；工单回调在本地模拟，未连接 ITSM。八工具选择和 B2.5C 是分别运行的场景。[模型选择入口](../scripts/itops/qwen_multi_tool_selection.py) · [B2.5B 幂等与审批](../scripts/itops/b25b_approval_e2e.py) · [B2.5C 端到端入口](../scripts/itops/b25c_qwen_approval_execution_e2e.py) · [现场测试](../tests/test_stage3d_b25c_approval_execution_e2e.py)

## Demo 3 · 正式日志如何证明逐条一致

**目的与输入。** 对 Linux 的正整数行号发起只读查询，例如 `{"name":"get_log_event","arguments":{"source":"Linux","line_id":1}}`。D.4 将同样的方法用于四库的每一行。先展示已验收的汇总，仅输出摘要和计数：

```powershell
$release = Get-Content -Raw -Encoding UTF8 reports/itops_v1/d4_release_consumption.json | ConvertFrom-Json
$release.datasets.PSObject.Properties | ForEach-Object {
    [pscustomobject]@{Dataset=$_.Name; Compared=$_.Value.records_retrieved_and_compared; SHA256=$_.Value.sha256}
} | Format-List
$release | Format-List status,records_compared
```

**预期输出与讲解。** Linux、OpenSSH、OpenStack、Apache 各 2,000 条，汇总 PASS、8000。打开后端构造函数，说明白名单加载及双来源摘要校验；再打开验收脚本 consume，指出它独立读取 JSONL，以每行完整对象校验运行时结果。event_id 定位模板，唯一记录由数据集与 line_id 确定。D.3 验证脱敏变换的重放，D.4 验证工具是否忠实返回同批记录。

**可选现场验证。** 已备齐正式本地发布文件、清单、统一验收报告及既有 SFT 文件时，可在演示副本中运行下列入口。预期打印 PASS 和报告路径；它会更新该副本的 JSON 验收报告。

```powershell
python scripts/itops/accept_release_loghub.py
```

**能力与限制。** 展示数据血缘、复合标识、字段保真和运行时证据。这里使用确定性工具输入，正式后端只读本地脱敏快照。8,000 条为一致性检查的记录数；实验没有测量日志分类准确率、吞吐或并发。[后端实现](../scripts/itops/release_loghub_backend.py) · [验收实现](../scripts/itops/accept_release_loghub.py) · [机器结果](../reports/itops_v1/d4_release_consumption.json) · [最终验收报告](../reports/itops_v1/D4_FINAL_ACCEPTANCE_REPORT.release.md)

D.4 的通用日志只读分支不消费 SecurityGate 配额。B2.5C 展示本地回调，不能据此承诺跨系统 exactly-once。
