# CallTune D.4 正式脱敏日志数据消费工程验收报告

**最终结论：PASS。** Linux、OpenSSH、OpenStack、Apache 四个发布文件均与脱敏清单和 D.3.3 验收摘要一致。通过现有策略链路检索并逐条取回 8,000 条记录，8,000 条与源文件中的 JSON 对象相等。全量 unittest 共 277 项，通过 277 项，失败 0 项。[机器可读验收结果](./d4_release_consumption.json)

## 1. 验收范围与开发任务

D.4 在 Windows 工程目录 `.`、Conda 环境 `calltune`、Python 3.11.18 下完成。数据范围为 `data/itops_v1/processed/loghub_release_sanitized_v1/` 下的四个正式脱敏 JSONL 文件。交付内容包括独立只读后端、策略批准后的执行接入、数据消费验收脚本、后端测试及 JSON 证据。D.3.3 的结论作为输入沿用；本阶段验证的是应用实际取回的数据。

## 2. 新增和修改的文件

| D.4 变更 | 文件（链接指向项目内实际位置） | 作用 |
| --- | --- | --- |
| 新增 | [scripts/itops/release_loghub_backend.py](../../scripts/itops/release_loghub_backend.py) | 固定数据源、核验发布文件、建立索引并实现两个只读工具 |
| 修改已有文件 | [scripts/itops/execution_orchestrator.py](../../scripts/itops/execution_orchestrator.py) | 策略放行后核对工具与参数摘要，区分正式后端和模拟后端的状态 |
| 新增 | [scripts/itops/accept_release_loghub.py](../../scripts/itops/accept_release_loghub.py) | 通过真实运行时比对记录和搜索结果，核对既有 SFT 契约，生成 JSON |
| 新增 | [tests/test_release_loghub_backend.py](../../tests/test_release_loghub_backend.py) | 验证查询、结果隔离、拒绝路径、执行状态和完整性失败处理 |
| 新增 | [reports/itops_v1/d4_release_consumption.json](./d4_release_consumption.json) | 保存逐库 SHA256、比对数量、搜索命中行号及 SFT 分割统计 |
| 本次新增 | `reports/itops_v1/D4_FINAL_ACCEPTANCE_REPORT.md` | 汇总已执行的验收、回归结果及交付边界 |

## 3. ReleaseLogHubBackend 核心实现

构造后端时，程序从固定发布目录加载白名单中的四个文件，以同一份文件字节计算 SHA256 并解析记录。每行核对 `source == "LogHub"`、`source_dataset`、从 1 起的整数 `line_id`、原结构字段 `source_fields.LineId`、格式为 `loghub:<数据集>:<六位行号>` 的 `record_id`，以及 `event_id` 与 `source_fields.EventId` 的一致性。摘要、标识或数量不符时，后端初始化失败。

| 工具 | 调用与结果 |
| --- | --- |
| `get_log_event` | 接收 `source` 和 `line_id`。`source` 选择对应的 `source_dataset` 索引。命中时返回完整记录的深拷贝，未命中时返回 `found=false`、`record=null`。 |
| `search_logs` | 接收 `source` 和 `query`，在 `raw_log`、`content`、`event_template`、`event_id` 中做忽略大小写的字面子串匹配。可按模板 `event_id` 及服务或组件精确过滤。按源文件顺序返回副本，默认上限 20，可设为 1–100。 |

两个工具共用现有 v1.1 参数契约。工具参数不能指定目录、文件名或替代清单。溯源字段位于结果外层，记录内原有字段、类型和缺失状态得以保留。[工具注册表](../../docs/itops/itops_tools_v1.1.json)

## 4. 正式数据消费与 SHA256 结果

下表的摘要取自发布文件的原始字节。四项均同时匹配脱敏清单的 `output_sha256` 和 D.3.3 报告的 `datasets.<数据集>.sha256`。后端还核对了两份依据中的记录数量和 D.3.3 的通过状态。[脱敏清单](../../data/itops_v1/manifests/loghub_release_sanitization_v1.json) · [D.3.3 统一质量验收](./c23d11d3_3_unified_quality_acceptance.json)

| 数据集 | 逐条取回且相等 | 文件 SHA256 | 模板搜索验收（默认上限 20） |
| --- | ---: | --- | --- |
| Linux | 2,000 / 2,000 | `95884ec3d4e56218d95b229a032dcfe5bc6cb86d53bca156df8eae5fa6fd8bcf` | E16，返回 20 条，前两行为 1、3 |
| OpenSSH | 2,000 / 2,000 | `2111ed4287c30a51783fd9c7e8479f6c5492fbe164901d8827a94023b8200f9e` | E27，返回 20 条，前两行为 1、15 |
| OpenStack | 2,000 / 2,000 | `47ef2980638fd323bc36037d3cb64fd2b4343d9dfa3470c5b63999e821ad307b` | E25，返回 20 条，前两行为 1、2 |
| Apache | 2,000 / 2,000 | `a6bb53ef8a958b886b7028532a54fe2911ee9dd49a6d396f189e5ff6121246d2` | E2，返回 20 条，前两行为 1、6 |

验收脚本独立读取正式文件作为期望值，对每个 `(source_dataset, line_id)` 发起一次受控查询，并比较完整 JSON 对象。比对覆盖嵌套结构、字段缺失、显式 `null` 和空容器，因此时间戳与严重等级的原始状态也在验收范围内。所有记录另行通过 `anomaly_label`、`root_cause` 均为 `null` 且无 `messages` 字段的检查。

搜索验收按每库第一条记录的模板标识查询，以源文件中该模板的前 20 条记录为期望值，核对返回内容、顺序和数量。表中同一模板命中多个行号，说明 `event_id` 表示事件模板；定位单条记录需要数据集与行号。JSON 证据只记录模板标识和命中行号，未收录日志正文。

## 5. 新增测试与全量回归

| 测试范围 | 通过 | 失败 | 计数口径 |
| --- | ---: | ---: | --- |
| 新后端专项 unittest | 7 | 0 | 单独运行，全部包含在全量 277 项中 |
| 原有 Stage 3D 只读兼容测试 | 16 | 0 | 由全量发现并运行，覆盖原有模拟接口和拒绝路径 |
| 全量 unittest | 277 | 0 | 终端结果为 `Ran 277 tests`、`OK`，错误 0 项 |
| 工具注册表参数边界用例 | 88 | 0 | 全量运行时由注册表测试脚本独立汇总，单列统计 |

新增 7 项分别验证跨库行号与返回对象隔离、字面搜索与组合过滤、后端参数边界、策略路由、参数摘要绑定、执行异常溯源，以及内存副本上的完整性失败。最后一项覆盖摘要不符、缺行、重复行和标识错配，避免修改正式文件。测试数依据 D.4 实际终端输出；JSON 文件记录的是数据消费与 SFT 契约结果。[专项测试](../../tests/test_release_loghub_backend.py) · [模拟后端回归](../../tests/test_stage3d_readonly.py) · [注册表边界用例](../../tests/test_tool_registry_boundaries.py)

## 6. 安全边界及模拟后端兼容性

宿主选择后端。模型调用先经 `ToolRuntime` 解析和 `PolicyEngine` 评估。只有策略明确允许且无需审批，编排器才恢复参数、核对工具名和参数摘要，并检查正式后端的工具白名单。后端执行入口再次按注册表校验参数。[运行时](../../scripts/itops/tool_runtime.py) · [策略引擎](../../scripts/itops/policy_engine.py) · [授权配置](../../config/itops_authorization_v1.json)

| 成功查询的证据 | 正式脱敏日志 | 模拟数据 |
| --- | --- | --- |
| 执行模式 | `release_loghub_local_read_only` | `synthetic_local_read_only` |
| 完成状态 | `release_execution_completed` | `synthetic_execution_completed` |
| 数据范围 | `loghub_release_sanitized_v1`，附数据集与文件 SHA256 | `in_memory_synthetic_fixtures` |
| 执行标志 | `release_backend_invoked=true`、`synthetic_backend_invoked=false`、`synthetic=false` | `synthetic_backend_invoked=true`、`synthetic=true` |
| `real_tool_executed` | `true`，表示实际查询本地正式快照 | `false`，表示使用内存模拟记录 |

专项测试确认路径越界参数、网络诊断和未授权服务器请求被拒绝；工单更新停在人工审批状态；策略允许但超出正式后端范围的工具返回 `backend_tool_unavailable`。这些路径均验证了后端调用次数为零。摘要错配同样阻止执行。正式查询逐次检查 `network_accessed=false` 与 `ticket_operation_executed=false`。原有模拟日志、运行手册、授权服务器状态查询及其安全断言通过回归。本阶段没有接入生产环境、网络设备或 ITSM。[SyntheticBackend](../../scripts/itops/synthetic_backend.py)

## 7. QLoRA SFT 数据契约

验收脚本只读加载既有 `audit_records` 校验逻辑，对三个历史版本的训练集和验证集共六个文件逐一核对。样本角色顺序为 `system → user → assistant`，assistant 内容为包含 `action`、`tool`、`arguments`、`missing` 的 JSON。校验覆盖 `call`、`clarify`、`no_tool` 的工具、参数及缺参约束。[现有样本校验逻辑](../../26_build_sft_pilot_v1_2.py)

| General Function Calling 数据版本 | 对应训练版本 | 训练条数 | 验证条数 | 契约结果 |
| --- | --- | ---: | ---: | --- |
| `sft_pilot_v0` | QLoRA v1 | 160 | 40 | 通过 |
| `sft_pilot_v1_1` | QLoRA v2 | 176 | 40 | 通过 |
| `sft_pilot_v1_2` | QLoRA v3 | 196 | 40 | 通过 |

上表为各版本的数据集规模，三版验证文件的 SHA256 相同。v3 训练代码将提示词位置的标签设为 `-100`，由 assistant 回答和结束标记提供监督。8,000 条 LogHub 记录用于工具运行时取证，没有对应的监督回答。D.4 新增 ITOPS SFT 样本 **0 条**，未重新训练 QLoRA，也未产生新的模型性能指标。[v3 训练入口](../../29_train_qlora_pilot_v3.py) · [六个分割文件的 SHA256](./d4_release_consumption.json)

## 8. 实际执行命令与证据

以下命令在项目根目录的 PowerShell 中执行过。它们用于复现既有结果，本报告编写期间没有重跑测试或数据验收。

```powershell
conda env list
python -V
git status --short --branch
python scripts/itops/accept_release_loghub.py
python -m unittest discover -s tests
python -m unittest discover -s tests -p test_release_loghub_backend.py -v
```

验收脚本两次生成的 JSON 经 `Get-FileHash` 比对一致，SHA256 为 `0d21eea16fadc9479451df72fa24626477aecbd59f255b51b65ac3a83b9eb463`。上文的四个数据文件摘要用于核验输入，此摘要用于核验输出报告。完整测试计数见第 5 节，复现所需的脚本、清单、注册表及证据文件均已在对应章节链接。

## 9. Git 工作树与交付状态

项目分支为 `master`，跟踪 `origin/master`。编写本报告时 HEAD 短哈希为 `0f5a990`，`git diff --cached --name-only` 输出为空。接手时 `.gitignore` 已有修改，`scripts/`、`tests/`、`reports/itops_v1/` 等目录已有未跟踪文件。第 2 节按实际开发动作列出归属；其中编排器在接手时已存在，Git 对该文件仍显示 `??`。实现、测试和报告以本地工作树文件交付，未执行暂存、commit 或 push。

## 10. 局限性、未完成事项与最终判定

- **数据适用范围**为四个固定文件的本地内存快照。本次证据覆盖 8,000 条记录的读取一致性和每库一次模板搜索；吞吐量、并发容量及生产部署未作评测。
- **脱敏范围**沿用既有发布清单。清单将动态账户标识、主机名或域名、UUID 等不透明标识符及私有系统路径列为仍需专项审查的类别。D.4 沿用发布数据和已有审计结果。
- **模型与标签**沿用现有 SFT 契约。此次验收使用确定的工具调用输入，验证策略、执行和数据溯源；模型自主选工具的准确率、异常识别和根因判断能力不在测量范围内。
- **未完成事项**：D.4 约定范围内无待完成的开发或验收项。Git 提交与推送仍待人工决定，D.5 未启动。

**D.4 最终验收结论：PASS。**
