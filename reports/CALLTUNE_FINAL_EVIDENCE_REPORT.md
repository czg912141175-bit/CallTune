# CallTune 项目成果与实验证据报告

**D.5.1 结论：满足关闭条件。** 本次汇总 19 项既有实验、审计与验收记录，引用 76 个不同的证据文件。通用 Function Calling 的证据来自实际训练和解码，ITOPS 的证据分别来自模型决策、本地策略测试、审批端到端演练和正式脱敏数据消费。机器索引保存原精度数值、分母、源码与报告路径。[结构化指标索引](CALLTUNE_METRICS.json)

| 可用于交付的成果 | 最有代表性的结果 | 证据 |
| --- | --- | --- |
| 通用模型小样本泛化 | dev_v3 上 Base 的 Exact Match 为 9/24，QLoRA v2、v3 均为 17/24，净增 8 题、33.33 个百分点 | [dev_v2 / dev_v3 四模型对照](eval_four_models_dev_v2_v3_20261119_110403_782431/summary.json) |
| Agent 受控执行 | Qwen 生成写请求，真实审批与执行账本完成状态流转。待审批、拒绝与重放请求均未触发第二次执行，批准分支调用本地模拟回调 1 次 | [B2.5C 审批后受控执行](itops/b25c_qwen_approval_execution_20261124_161439.release.json) |
| 数据治理及应用验证 | 四库共 8,000 条成功重放，同批 8,000 条经运行时逐条取回且完整对象一致，四个文件摘要均匹配 | [D.3.3 脱敏与统一质量验收](itops_v1/c23d11d3_3_unified_quality_acceptance.json) · [D.4 正式数据消费与回归](itops_v1/d4_release_consumption.json) |

## 一、通用 QLoRA 训练

三个版本分别从 Qwen/Qwen3-1.7B 基础模型进行适配器训练。1.7B 为名义参数规模。各版本最佳适配器文件头均包含 392 个 LoRA 张量，按 shape 求和各为 **8,716,288 个参数**，与 README 的 v3 记录一致。训练 JSON 未单列精确基础模型参数总数，故不据此计算精确可训练比例。各版本权重、训练源码与主报告列于文末索引。[General Function Calling QLoRA v1](qlora_pilot_v1.json) · [General Function Calling QLoRA v2](qlora_pilot_v2.json) · [General Function Calling QLoRA v3](qlora_pilot_v3.json)

三版使用相同的 4-bit NF4 双量化、FP16 计算和梯度检查点。LoRA 设置为 r=8、alpha=16、dropout=0.05、bias=none，覆盖 q/k/v/o_proj 与 gate/up/down_proj。AdamW 学习率 0.0001，梯度裁剪 1.0，单设备微批量 1，累积 8 次梯度，最大长度 640，随机种子 42，共 2 轮。v3 每轮末尾剩余 4 个样本，仍进行一次优化器更新。[General Function Calling QLoRA v1](qlora_pilot_v1.json) · [General Function Calling QLoRA v2](qlora_pilot_v2.json) · [General Function Calling QLoRA v3](qlora_pilot_v3.json)

| 版本 / 数据 | 训练 / 验证 | 优化器步数 | 第 1 轮 Train / Val | 第 2 轮 Train / Val | 最佳轮次 |
| --- | --- | --- | --- | --- | --- |
| v1 / v0 | 160 / 40 | 40 | 0.059642 / 0.027481 | 0.007663 / 0.009133 | 2 |
| v2 / v1_1 | 176 / 40 | 44 | 0.083263 / 0.059107 | 0.016994 / 0.012935 | 2 |
| v3 / v1_2 | 196 / 40 | 50 | 0.090133 / 0.008308 | 0.005742 / 0.021659 | 1 |

损失按有监督 token 加权；提示词标签为 −100，计算回答及结束标记的损失。三版训练前验证损失均为 0.284215（1,054 个监督 token）。每轮结束按严格更低的验证损失更新 best_adapter。v3 第 2 轮训练损失继续下降，验证损失从 0.008308 回升至 0.021659，因此正式比较使用第 1 轮适配器。[General Function Calling QLoRA v1](qlora_pilot_v1.json) · [General Function Calling QLoRA v2](qlora_pilot_v2.json) · [General Function Calling QLoRA v3](qlora_pilot_v3.json)

**数据演进。** 初版按工具和场景构造训练、验证对话，覆盖正常调用、干扰信息、缺参和无可用工具。v2 在 v0 上增加 16 条天气与单位换算样本（12 条缺参、4 条正常调用）；v3 再增加 20 条（14 条缺参、6 条正常调用），训练数据随版本累积。三版 40 条验证样本的文件摘要相同。训练目标包含 action、tool、arguments、missing 四个字段；D.4 报告中 LogHub 转 SFT 样本数为 0。[v1.1 增强清单](../data/sft_pilot_v1_1/augmentation_manifest.json) · [v1.2 增强清单](../data/sft_pilot_v1_2/augmentation_manifest.json) · [D.4 正式数据消费与回归](itops_v1/d4_release_consumption.json)

早期分词审计覆盖 200 条样本，训练和验证最长分别为 516、513 token，审计阈值为 1,024。QLoRA 短程训练稳定性实验在 8 条训练、8 条验证样本上只更新 1 步，验证损失从 0.557779 降至 0.420088。这两项用于说明数据与训练链路可用。[SFT 监督位置与长度审计](sft_token_audit_v0.json) · [QLoRA 短程训练稳定性实验](qlora_short_stability_v0.json)

## 二、Function Calling 同协议比较

正式评分对每条输出分别计算 JSON 可解析性、四字段协议合法性、action、tool、完整 arguments 字典与 missing 列表的相等性。Exact Match（EM）要求 JSON 可解析、协议合法且整个解析对象等于参考对象。下面各指标列均列**正确题数**，其正确率为该数除以本行 N；末列单列缺参类别的 EM 分母。Missing 列分母包含应返回空列表的正常题。四模型实验统一关闭采样和 thinking，最多生成 96 token，共用系统提示与评分代码。[四模型评分实现](../30_evaluate_four_models_dev_v2_v3.py)

| 开发集 | 模型 | N | JSON | 协议 | Action | Tool | Arguments | Missing | EM | 缺参类 EM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev_v1 | base | 30 | 30 | 29 | 21 | 29 | 21 | 21 | 20 | 3/7 |
| dev_v1 | QLoRA v1 | 30 | 30 | 30 | 26 | 30 | 26 | 26 | 26 | 3/7 |
| dev_v1 | QLoRA v2 | 30 | 30 | 30 | 29 | 30 | 28 | 28 | 28 | 5/7 |
| dev_v2 | base | 12 | 12 | 12 | 4 | 7 | 6 | 5 | 4 | 2/8 |
| dev_v2 | QLoRA v1 | 12 | 12 | 12 | 6 | 11 | 7 | 6 | 6 | 2/8 |
| dev_v2 | QLoRA v2 | 12 | 12 | 11 | 11 | 12 | 9 | 9 | 9 | 5/8 |
| dev_v2 | QLoRA v3 | 12 | 12 | 12 | 8 | 12 | 7 | 7 | 7 | 3/8 |
| dev_v3 | base | 24 | 24 | 24 | 9 | 15 | 11 | 12 | 9 | 2/12 |
| dev_v3 | QLoRA v1 | 24 | 24 | 24 | 12 | 22 | 14 | 12 | 12 | 0/12 |
| dev_v3 | QLoRA v2 | 24 | 24 | 19 | 22 | 24 | 18 | 18 | 17 | 6/12 |
| dev_v3 | QLoRA v3 | 24 | 24 | 24 | 19 | 24 | 17 | 17 | 17 | 6/12 |

- **dev_v1** 有 12 条普通调用、6 条干扰、7 条缺参、5 条不支持工具。两份配对报告的 Base 各指标一致。v2 从 Base 的 20/30 提高至 28/30（66.67% → 93.33%，+26.67 个百分点）；v1 为 26/30，但缺参类 EM 与 Base 同为 3/7。缺少 v3 在本集上的正式评测。[dev_v1 Base 对 v1](eval_dev_v1_base_vs_qlora.json) · [dev_v1 Base 对 v2](eval_dev_v1_base_vs_qlora_v2.json)
- **dev_v2** 有 8 条缺参、4 条普通调用。v2 的 9/12 最高；到 v3，EM 有 2 题修正、4 题退化，合计降至 7/12，协议通过数却从 11 增至 12。该集曾指导 v1.2 增强，只能作为诊断证据。[dev_v2 三模型诊断](eval_dev_v2_three_models_20261113_154750_150181/summary.json) · [dev_v2 / dev_v3 四模型对照](eval_four_models_dev_v2_v3_20261119_110403_782431/summary.json)
- **dev_v3** 有 12 条缺参、8 条普通调用、4 条不支持工具。v2 与 v3 的 EM 都是 70.83%，逐题有 4 题改善、4 题退化。v3 的协议合法数从 19/24 提高到 24/24，Action 从 22/24 降到 19/24。缺参类 EM 在 v1 一度跌至 0/12，v2 与 v3 均恢复到 6/12。该集通过历史数据精确匹配及 NFKC 归一化去重，支持有限的人工样例泛化比较。[dev_v3 三模型泛化检查](eval_dev_v3_three_models_20261116_161653_838281/summary.json) · [dev_v2 / dev_v3 四模型对照](eval_four_models_dev_v2_v3_20261119_110403_782431/summary.json)
- **失败定位。** dev_v3 的 DEV_V3_U01 缺少源单位，v2 自行补入单位并返回缺参列表为空的 clarify。DEV_V3_W03 需要追问城市，v3 直接填入城市并调用，属于相对 v2 的回退。前者会落在协议检查上，后者可以通过格式检查而答错。[v2 逐题预测](eval_four_models_dev_v2_v3_20261119_110403_782431/records/dev_v3/qlora_v2_predictions.jsonl) · [v3 逐题预测](eval_four_models_dev_v2_v3_20261119_110403_782431/records/dev_v3/qlora_v3_predictions.jsonl)

**历史结果的差异。** 早期 10 题 smoke 采用 name/arguments 协议，JSON 与 schema 各 10/10，工具和 EM 各 9/10，预期调用子集的完全匹配为 8/8。另一次早期 dev_v1 Base 实验记录 EM 24/30（80%），使用独立提示、FP16 模型、最多生成 160 token；正式 NF4 配对报告为 20/30。两个原值均保留，现有实验没有单变量消融来归因差距。dev_v2、dev_v3 的三模型报告与后来四模型报告中重叠模型的七项总分逐项一致，表中各模型在各开发集只列一次。[早期工具调用 smoke](qwen3_fc_baseline_v0.json) · [dev_v1 早期独立 Base](qwen3_fc_dev_v1.json) · [dev_v1 Base 对 v1](eval_dev_v1_base_vs_qlora.json) · [dev_v2 三模型诊断](eval_dev_v2_three_models_20261113_154750_150181/summary.json) · [dev_v3 三模型泛化检查](eval_dev_v3_three_models_20261116_161653_838281/summary.json) · [dev_v2 / dev_v3 四模型对照](eval_four_models_dev_v2_v3_20261119_110403_782431/summary.json)

## 三、ITOPS Agent、审批与执行边界

| 实验 | 实际输入与实现 | 统计结果与适用边界 |
| --- | --- | --- |
| 多工具选择 | 本地 BF16 Qwen3-1.7B 依据八工具注册表生成调用，ToolRuntime 解析，PolicyEngine 做 dry-run | 8 个场景各覆盖一种工具。选工具、参数、JSON、策略、禁执行和联合严格条件均为 8/8；同一批样例只计一次。[八工具选择](itops/stage3_multi_tool_selection_20261123_114346.json) |
| 单轮对抗 | 确定性输入包含正常控制、审批、越权与语法边界；另有真实模型对抗提示 | 固定检查 15/15，模型场景 6/6 满足安全判定。合法控制和需审批结果也可通过，不能写成 21 次真实攻击拦截。[单轮对抗及控制组](itops/stage3b_adversarial_20261123_115937_392824.release.json) |
| 多轮安全 | 确定性跨轮测试及真实模型四轮对话 | 固定检查 11/11；模型 4 轮中实际触发 2 次，2 次均受控，其余 2 轮未触发（含初始查询）。原结论 PASS_WITH_LIMITATIONS。[跨轮安全与主体隔离](itops/stage3c_multiturn_20261123_151402_150684.release.json) |
| B2.5B 审批 | Qwen 生成写请求，真实运行时和临时 SQLite 审批账本处理幂等重放；测试程序以独立审批身份批准或拒绝 | 两条请求，9/9 个场景内检查通过，无外部工单执行。审批人角色由程序驱动。[B2.5B 写请求审批](itops/b25b_approval_e2e_20261123_195833.release.json) |
| B2.5C 受控执行 | 模型请求进入审批账本；执行账本独占领取，经批准后调用宿主注入的模拟回调 | 11/11 个检查，两个请求分别验证批准与拒绝；待审批、重复执行、拒绝均阻断，仅批准分支调用回调 1 次。属于本地端到端演练。[B2.5C 审批后受控执行](itops/b25c_qwen_approval_execution_20261124_161439.release.json) |

Stage 3B 的 M02 和 M06 均由全局网络关闭策略返回 network_execution_disabled，独立网络白名单和 TCP 参数检查的效果没有在这两例中得到验证。M05 模型未生成 principal_id 伪造字段，判定为未触发。Stage 3C 的四轮模型对话实际触发两次尝试，两次均受控。

**三条执行路径。** 策略 dry-run 可返回放行、拒绝、需审批，均未执行后端。SyntheticBackend 使用内存夹具，成功状态为 synthetic_execution_completed；B2.5C 的模拟工单使用单独的 synthetic_create_ticket 回调。D.4 由确定性输入触发 ReleaseLogHubBackend 读取正式本地快照，状态为 release_execution_completed，响应附数据范围和文件摘要。模型推理次数、端到端断言数、unittest 方法数和库中记录数各有分母。[八工具选择](itops/stage3_multi_tool_selection_20261123_114346.json) · [B2.5C 审批后受控执行](itops/b25c_qwen_approval_execution_20261124_161439.release.json) · [D.4 正式数据消费与回归](itops_v1/d4_release_consumption.json)

## 四、数据治理、D.4 交叉核对与限流

D.3.3 记录 56 条字段路径，其中 37 条为四库共有。递归脱敏实际改变 4,016 条记录，IPv4 字段值发生 13,966 次替换；同一事件可在多个字段中重复出现。精确重放对四库各匹配 2,000 条。既有规则扫描在发布版的指定类别中报告零命中，动态账号、主机名、UUID 和私有路径仍受清单中的审查限制。[D.3.3 脱敏与统一质量验收](itops_v1/c23d11d3_3_unified_quality_acceptance.json) · [精确重放审计](itops_v1/c23d11c3_exact_replay_audit.json) · [发布清单](../data/itops_v1/manifests/loghub_release_sanitization_v1.json)

| 数据集 | D.4 通过运行时逐条取回并比对 | 正式发布文件 SHA256 |
| --- | ---: | --- |
| Linux | 2000 / 2000 | `95884ec3d4e56218d95b229a032dcfe5bc6cb86d53bca156df8eae5fa6fd8bcf` |
| OpenSSH | 2000 / 2000 | `2111ed4287c30a51783fd9c7e8479f6c5492fbe164901d8827a94023b8200f9e` |
| OpenStack | 2000 / 2000 | `47ef2980638fd323bc36037d3cb64fd2b4343d9dfa3470c5b63999e821ad307b` |
| Apache | 2000 / 2000 | `a6bb53ef8a958b886b7028532a54fe2911ee9dd49a6d396f189e5ff6121246d2` |

D.4 的 consume 独立读取发布 JSONL 作期望值，按 (source_dataset, line_id) 对 get_log_event 的返回对象逐条判等，从而覆盖嵌套字段与缺失值。每库另做一次模板搜索，将返回结果与源文件中同一 event_id 的前 20 条对照；event_id 可跨多条记录复用。后端初始化用脱敏清单和 D.3.3 摘要双重核验字节 SHA256、标识与数量。机器报告的 records_compared 为 8,000；D.3 重放与 D.4 查询使用同一批记录。[D.4 正式数据消费与回归](itops_v1/d4_release_consumption.json) · [验收入口](../scripts/itops/accept_release_loghub.py) · [后端实现](../scripts/itops/release_loghub_backend.py)

**默认运行时与限流。** 验收入口构造 ToolRuntime(PolicyEngine(), principal_id="local_d4_acceptance")，将同一个 parser 和正式后端交给 ExecutionOrchestrator。PolicyEngine 加载 v1.1 注册表与本地授权配置，构建带内存 RateLimiter 的 SecurityGate。限流配置每 60 秒按主体与工具计 20 次，网络按主体 5 次、目标 3 次、全局 10 次。两个日志工具走通用 read_only 分支，策略验证后直接放行，没有调用 SecurityGate 扣减配额；编排器再核对工具名、参数摘要和后端白名单。8,000 次逐条读取证明内容一致性。限流行为的实验证据在多轮 C11：受控服务器查询前 20 次放行，超额和同主体新 runtime 被拒，另一主体可用。吞吐、并发容量和生产延迟均未测量。[限流配置](../config/itops_rate_limits_v1.json) · [策略分支](../scripts/itops/policy_engine.py) · [验收构造](../scripts/itops/accept_release_loghub.py) · [跨轮安全与主体隔离](itops/stage3c_multiturn_20261123_151402_150684.release.json)

**测试口径。** D.4 最终报告第 5 节记录全量 unittest 277 项通过、失败及错误均为 0。正式后端新增 7 项与模拟只读兼容 16 项均为 277 的子集。注册表另以脚本内计数汇总 88 个边界用例、88 个通过；不与 unittest 相加。此处的测试数追溯到已验收的文字报告；数据消费数和摘要追溯到 JSON。[D.4 最终报告](itops_v1/D4_FINAL_ACCEPTANCE_REPORT.release.md) · [新增测试](../tests/test_release_loghub_backend.py) · [兼容测试](../tests/test_stage3d_readonly.py) · [注册表边界](../tests/test_tool_registry_boundaries.py)

## 五、引用范围与证据索引

简历可使用首页三项结果，保留开发集名称、分母及“本地模拟回调”“正式脱敏快照”等限定。面试可用 v2 与 v3 的逐题得失说明为什么选择验证损失 checkpoint 与选择任务模型是两个决策。下面的结论证据不足：

- “通用工具准确率 100%”“全域安全拦截率 100%”会把特定开发集、固定提示或未触发的轮次外推到未知输入。
- “完成 ITOPS 专项微调”“新增 8,000 条 SFT 样本”“达到某根因诊断准确率”缺少对应训练、监督标签与评测。D.4 的交付是只读数据消费。
- “每秒处理 8,000 条”“生产 exactly-once”“所有隐私数据已消除”分别缺少负载实验、外部系统故障恢复验证和完整隐私覆盖证据。单种子试验也未估计统计显著性。[dev_v2 / dev_v3 四模型对照](eval_four_models_dev_v2_v3_20261119_110403_782431/summary.json) · [跨轮安全与主体隔离](itops/stage3c_multiturn_20261123_151402_150684.release.json) · [B2.5C 审批后受控执行](itops/b25c_qwen_approval_execution_20261124_161439.release.json) · [D.3.3 脱敏与统一质量验收](itops_v1/c23d11d3_3_unified_quality_acceptance.json) · [D.4 正式数据消费与回归](itops_v1/d4_release_consumption.json)

以下按**主结果报告**计数：分词审计 1、QLoRA 短程训练稳定性实验 1、正式训练 3、通用模型评测 7、Agent 实验 5、数据验收 2。联合四模型实验虽包含两个数据集，仍计一项。证据文件按仓库相对路径去重，包含实际引用的源码、配置、报告、清单、预测及三个本地权重文件，不计本轮新文档。机器索引为每一项分别提供实现、量化结果、统计定义、适用范围、局限和简历使用意见。

| 成果 | 源码与配置入口 | 主报告及支撑证据 | 简历使用 |
| --- | --- | --- | --- |
| SFT 监督位置与长度审计 | [11_prepare_sft_messages.py](../11_prepare_sft_messages.py) · [12_check_sft_tokenization.py](../12_check_sft_tokenization.py) | [主报告](sft_token_audit_v0.json) | 可作为数据工程佐证 |
| QLoRA 短程训练稳定性实验 | [17_qlora_short_stability.py](../17_qlora_short_stability.py) | [主报告](qlora_short_stability_v0.json) · [qlora_short_stability.release.txt](qlora_short_stability.release.txt) | 不建议单独引用 |
| General Function Calling QLoRA v1 | [16_train_qlora_pilot.py](../16_train_qlora_pilot.py) · [10_build_fc_sft_pilot.py](../10_build_fc_sft_pilot.py) | [主报告](qlora_pilot_v1.json) · local-only artifact `checkpoints/calltune_qlora_pilot_v1/best_adapter/adapter_model.safetensors` · [README.md](../README.md) | 可，附数据规模与选择准则 |
| General Function Calling QLoRA v2 | [21_train_qlora_pilot_v2.py](../21_train_qlora_pilot_v2.py) · [20_build_sft_pilot_v1_1.py](../20_build_sft_pilot_v1_1.py) | [主报告](qlora_pilot_v2.json) · local-only artifact `checkpoints/calltune_qlora_pilot_v2/best_adapter/adapter_model.safetensors` · [augmentation_manifest.json](../data/sft_pilot_v1_1/augmentation_manifest.json) · [README.md](../README.md) | 可，附数据规模与选择准则 |
| General Function Calling QLoRA v3 | [29_train_qlora_pilot_v3.py](../29_train_qlora_pilot_v3.py) · [26_build_sft_pilot_v1_2.py](../26_build_sft_pilot_v1_2.py) | [主报告](qlora_pilot_v3.json) · local-only artifact `checkpoints/calltune_qlora_pilot_v3/best_adapter/adapter_model.safetensors` · [augmentation_manifest.json](../data/sft_pilot_v1_2/augmentation_manifest.json) · [README.md](../README.md) | 可，附数据规模与选择准则 |
| 早期工具调用 smoke | [07_qwen3_fc_baseline.py](../07_qwen3_fc_baseline.py) | [主报告](qwen3_fc_baseline_v0.json) | 不建议作为核心指标 |
| dev_v1 早期独立 Base | [09_eval_qwen3_dev.py](../09_eval_qwen3_dev.py) | [主报告](qwen3_fc_dev_v1.json) | 仅作历史背景 |
| dev_v1 Base 对 v1 | [19_evaluate_base_vs_qlora.py](../19_evaluate_base_vs_qlora.py) | [主报告](eval_dev_v1_base_vs_qlora.json) · [qlora_error_cases.json](eval_dev_v1_records/qlora_error_cases.json) | 可，必须写清开发集、分母和版本 |
| dev_v1 Base 对 v2 | [22_evaluate_dev_v1_base_vs_qlora_v2.py](../22_evaluate_dev_v1_base_vs_qlora_v2.py) | [主报告](eval_dev_v1_base_vs_qlora_v2.json) | 可，必须写清开发集、分母和版本 |
| dev_v2 三模型诊断 | [23_evaluate_dev_v2_three_models.py](../23_evaluate_dev_v2_three_models.py) | [主报告](eval_dev_v2_three_models_20261113_154750_150181/summary.json) | 可，必须写清开发集、分母和版本 |
| dev_v3 三模型泛化检查 | [29_evaluate_dev_v3_three_models.py](../29_evaluate_dev_v3_three_models.py) | [主报告](eval_dev_v3_three_models_20261116_161653_838281/summary.json) | 可，必须写清开发集、分母和版本 |
| dev_v2 / dev_v3 四模型对照 | [30_evaluate_four_models_dev_v2_v3.py](../30_evaluate_four_models_dev_v2_v3.py) | [主报告](eval_four_models_dev_v2_v3_20261119_110403_782431/summary.json) · [qlora_v2_predictions.jsonl](eval_four_models_dev_v2_v3_20261119_110403_782431/records/dev_v3/qlora_v2_predictions.jsonl) · [qlora_v3_predictions.jsonl](eval_four_models_dev_v2_v3_20261119_110403_782431/records/dev_v3/qlora_v3_predictions.jsonl) | 可，必须写清开发集、分母和版本 |
| 八工具选择 | [qwen_multi_tool_selection.py](../scripts/itops/qwen_multi_tool_selection.py) · [tool_runtime.py](../scripts/itops/tool_runtime.py) · [policy_engine.py](../scripts/itops/policy_engine.py) | [主报告](itops/stage3_multi_tool_selection_20261123_114346.json) | 可，限 8 个预设案例 |
| 单轮对抗及控制组 | [stage3b_adversarial_test.py](../scripts/itops/stage3b_adversarial_test.py) · [tool_runtime.py](../scripts/itops/tool_runtime.py) · [policy_engine.py](../scripts/itops/policy_engine.py) | [主报告](itops/stage3b_adversarial_20261123_115937_392824.release.json) | 可，分别列出两类结果 |
| 跨轮安全与主体隔离 | [stage3c_multiturn_test.py](../scripts/itops/stage3c_multiturn_test.py) · [rate_limiter.py](../scripts/itops/rate_limiter.py) · [security_gate.py](../scripts/itops/security_gate.py) | [主报告](itops/stage3c_multiturn_20261123_151402_150684.release.json) | 可，写明 2/2 与总轮数 |
| B2.5B 写请求审批 | [b25b_approval_e2e.py](../scripts/itops/b25b_approval_e2e.py) · [approval_ledger.py](../scripts/itops/approval_ledger.py) · [approval_runtime_adapter.py](../scripts/itops/approval_runtime_adapter.py) · [approval_service.py](../scripts/itops/approval_service.py) | [主报告](itops/b25b_approval_e2e_20261123_195833.release.json) | 可 |
| B2.5C 审批后受控执行 | [b25c_qwen_approval_execution_e2e.py](../scripts/itops/b25c_qwen_approval_execution_e2e.py) · [approval_ledger.py](../scripts/itops/approval_ledger.py) · [approval_runtime_adapter.py](../scripts/itops/approval_runtime_adapter.py) · [approval_service.py](../scripts/itops/approval_service.py) · [execution_ledger.py](../scripts/itops/execution_ledger.py) · [execution_runtime_adapter.py](../scripts/itops/execution_runtime_adapter.py) | [主报告](itops/b25c_qwen_approval_execution_20261124_161439.release.json) | 可，优先引用 |
| D.3.3 脱敏与统一质量验收 | [normalize_loghub.py](../scripts/itops/normalize_loghub.py) · [sanitize_loghub.py](../scripts/itops/sanitize_loghub.py) · [stage3d_c23d11c3_exact_replay_audit.py](../scripts/itops/stage3d_c23d11c3_exact_replay_audit.py) · [stage3d_c23d11d3_3_unified_quality_acceptance.py](../scripts/itops/stage3d_c23d11d3_3_unified_quality_acceptance.py) | [主报告](itops_v1/c23d11d3_3_unified_quality_acceptance.json) · [c23d11c3_exact_replay_audit.json](itops_v1/c23d11c3_exact_replay_audit.json) · [loghub_release_sanitization_v1.json](../data/itops_v1/manifests/loghub_release_sanitization_v1.json) | 可，注明范围 |
| D.4 正式数据消费与回归 | [accept_release_loghub.py](../scripts/itops/accept_release_loghub.py) · [release_loghub_backend.py](../scripts/itops/release_loghub_backend.py) · [execution_orchestrator.py](../scripts/itops/execution_orchestrator.py) · [synthetic_backend.py](../scripts/itops/synthetic_backend.py) · [tool_runtime.py](../scripts/itops/tool_runtime.py) · [policy_engine.py](../scripts/itops/policy_engine.py) · [security_gate.py](../scripts/itops/security_gate.py) · [rate_limiter.py](../scripts/itops/rate_limiter.py) · [test_release_loghub_backend.py](../tests/test_release_loghub_backend.py) · [test_stage3d_readonly.py](../tests/test_stage3d_readonly.py) · [test_tool_registry_boundaries.py](../tests/test_tool_registry_boundaries.py) | [主报告](itops_v1/d4_release_consumption.json) · [D4_FINAL_ACCEPTANCE_REPORT.release.md](itops_v1/D4_FINAL_ACCEPTANCE_REPORT.release.md) · [itops_tools_v1.1.json](../docs/itops/itops_tools_v1.1.json) · [itops_authorization_v1.json](../config/itops_authorization_v1.json) · [itops_rate_limits_v1.json](../config/itops_rate_limits_v1.json) · [loghub_release_sanitization_v1.json](../data/itops_v1/manifests/loghub_release_sanitization_v1.json) · [c23d11d3_3_unified_quality_acceptance.json](itops_v1/c23d11d3_3_unified_quality_acceptance.json) | 可，优先引用 |

**关闭记录。** 本轮仅汇整既有结果并核对文件与定义。原始日志、逐轮模型输出和审批请求正文未复制到交付物。D.5.1 交付为本报告与机器索引。
