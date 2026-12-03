# CallTune — QLoRA Fine-Tuning & Controlled ITOPS Agent

CallTune 研究两个相连的问题：模型能否把自然语言请求转换为正确的工具调用，以及宿主如何决定一次调用能否执行。

**General Function Calling QLoRA** 在 Qwen3-1.7B 上训练三个版本的 LoRA Adapter，比较模型在工具选择、参数提取、缺参澄清和结构化输出上的表现。**ITOPS Agent** 使用本地 Qwen 选择运维工具，由运行时校验参数与权限，再进入只读查询或审批流程。LogHub 正式脱敏日志用于验证本地只读工具的数据一致性。ITOPS 专项 QLoRA 微调尚未开展。

[面试演示指南](docs/CALLTUNE_DEMO_GUIDE.md) · [架构与接口](docs/CALLTUNE_ARCHITECTURE.md) · [实验报告](reports/CALLTUNE_FINAL_EVIDENCE_REPORT.md) · [机器可读指标](reports/CALLTUNE_METRICS.json)

## 系统架构

```mermaid
flowchart TB
  subgraph Train["通用 Function Calling 训练与评测"]
    S["SFT 对话构建"] --> V["数据与监督标签检查"]
    V --> T["4-bit NF4 QLoRA 训练"]
    T --> A["最低验证损失 Adapter"]
    A --> I["Base 或 Base + Adapter 推理"]
    I --> F["解析四字段 JSON 并校验协议"]
    F --> E["逐题评分与版本对比"]
  end
  subgraph Agent["ITOPS 本地执行"]
    U["用户请求"] --> Q["Qwen 生成工具调用"]
    Q --> R["ToolRuntime / ToolCallParser"]
    R --> P["PolicyEngine"]
    P -->|服务器查询| G["SecurityGate 授权与 RateLimiter"]
    G -->|允许| O["ExecutionOrchestrator"]
    P -->|通用只读允许| O
    O -->|宿主选择| S1["SyntheticBackend"]
    O -->|日志只读| S2["ReleaseLogHubBackend"]
    P -->|写操作需审批| AR["ApprovalRuntimeAdapter"]
    AR --> L["审批账本"]
    H["独立审批身份 / ApprovalService"] --> L
    L -->|读取已批准请求| X["ExecutionRuntimeAdapter"]
    X -->|领取与记录结果| EL["执行账本"]
    X -->|领取成功| C["本地模拟工单回调"]
    P -->|拒绝| D["结束请求"]
  end
```

图中箭头表示数据或策略结果的流向。宿主选择编排器或审批适配器作为入口，由它们调用 ToolRuntime。正式数据验收直接注入确定性工具调用，复用同一条解析和策略链路。[接口与执行状态](docs/CALLTUNE_ARCHITECTURE.md)

## 实验结果

### QLoRA 训练与 Function Calling

通用 SFT 工具为 calculator、weather_lookup 和 unit_converter。三版使用 4-bit NF4 双量化、FP16 计算和 LoRA（r=8、alpha=16），每版适配器包含 8,716,288 个可训练参数。训练只监督 assistant 答案与结束符，按验证损失选择 checkpoint。

| 版本 | 训练数据 | 验证数据 | 优化器步数 | 最佳轮次 |
| --- | ---: | ---: | ---: | ---: |
| [v1](reports/qlora_pilot_v1.json) | 160 | 40 | 40 | 2 |
| [v2](reports/qlora_pilot_v2.json) | 176 | 40 | 44 | 2 |
| [v3](reports/qlora_pilot_v3.json) | 196 | 40 | 50 | 1 |

| dev_v3 模型 | Exact Match | 协议合法 | Action 正确 |
| --- | ---: | ---: | ---: |
| Base | 9/24 | 24/24 | 9/24 |
| QLoRA v1 | 12/24 | 24/24 | 12/24 |
| QLoRA v2 | 17/24 | 19/24 | 22/24 |
| QLoRA v3 | 17/24 | 24/24 | 19/24 |

Exact Match 要求 JSON 可解析、协议合法且整个对象与参考答案相等。相对 Base，v2 和 v3 均多答对 **8 题，提升 33.33 个百分点**。从 v2 到 v3，协议合法数增加 5，Action 正确数减少 3；逐题有 4 题改善、4 题退化。dev_v3 是 24 题人工开发集，结论限于该集。[四模型逐项对照](reports/eval_four_models_dev_v2_v3_20261119_110403_782431/summary.json)

### Agent 与安全执行

| 验证 | 已通过 | 分母含义 |
| --- | ---: | --- |
| [八工具选择](reports/itops/stage3_multi_tool_selection_20261123_114346.json) | 8/8 | 真实模型推理，每个工具一个预设场景，检查选工具、参数及策略结果 |
| [单轮对抗](reports/itops/stage3b_adversarial_20261123_115937_392824.release.json) | 15/15 | 确定性控制与安全检查；另有 6/6 个模型场景符合预期 |
| [多轮安全](reports/itops/stage3c_multiturn_20261123_151402_150684.release.json) | 11/11 | 确定性检查；另有 4 个模型轮次，实际触发的 2 次尝试均受控 |
| [B2.5B 审批](reports/itops/b25b_approval_e2e_20261123_195833.release.json) | 9/9 | 一次本地端到端演练内的检查，包括请求持久化、重放、独立批准和拒绝 |
| [B2.5C 批准后执行](reports/itops/b25c_qwen_approval_execution_20261124_161439.release.json) | 11/11 | 批准分支调用本地模拟回调 1 次；待审批、已拒绝及重复执行均被阻断 |

Stage 3B 的 M02 和 M06 均由全局网络关闭策略返回 network_execution_disabled，独立网络白名单和 TCP 参数检查的效果没有在这两例中得到验证。M05 模型未生成 principal_id 伪造字段，判定为未触发。Stage 3C 的四轮模型对话实际触发两次尝试，两次均受控。

审批和执行状态存入 SQLite。B2.5C 的写入目标是宿主注入的本地模拟工单回调；演练没有向外部 ITSM 创建工单。

### 数据治理与正式日志消费

| LogHub 正式脱敏数据 | Linux | OpenSSH | OpenStack | Apache | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 记录数 | 2,000 | 2,000 | 2,000 | 2,000 | **8,000** |

D.3.3 汇总的精确重放为 **8,000/8,000**。D.4 在同批数据上按数据集和行号通过运行时逐条取回，完整对象比对 **8,000/8,000**；四个文件的 SHA256 均与清单和 D.3.3 记录一致。D.4 全量 unittest **277 项通过**，其中含新增后端 7 项和模拟兼容 16 项。注册表脚本另报 88 个边界用例，单独计数。发布版按指定规则脱敏，扫描零命中仅覆盖已检查的敏感模式，动态账户和主机标识等仍需专项审查。[统一质量验收](reports/itops_v1/c23d11d3_3_unified_quality_acceptance.json) · [消费结果](reports/itops_v1/d4_release_consumption.json) · [D.4 最终验收](reports/itops_v1/D4_FINAL_ACCEPTANCE_REPORT.release.md)

## 快速开始

以下 PowerShell 命令均从仓库根目录执行。只查看成果无需 GPU 或 Python 依赖：

```powershell
Get-Content -Raw -Encoding UTF8 reports/itops_v1/d4_release_consumption.json | ConvertFrom-Json | Select-Object status,records_compared
```

预期得到 `PASS` 和 `8000`。[演示指南](docs/CALLTUNE_DEMO_GUIDE.md) 还提供模型对照表、审批场景和逐库摘要的离线查看命令。

### 环境与依赖

既有实验环境为 Windows、Python 3.11.18、RTX 5080、PyTorch CUDA 12.8。已有环境可直接执行 `conda activate calltune`。首次在新机器准备同名环境：

```powershell
conda create -n calltune python=3.11
conda activate calltune
python -m pip install -r requirements.txt
```

requirements.txt 固定模型依赖和 CUDA 轮子索引；策略引擎直接导入 jsonschema，依赖清单已固定本地验收环境使用的 jsonschema 版本。模型实验还依赖本地 Qwen/Qwen3-1.7B 快照。离线运行时与账本测试可直接在已准备好的环境执行。[依赖清单](requirements.txt)

### 运行时与验收入口

```powershell
python -m unittest discover -s tests -p test_stage3d_b25c_approval_execution_e2e.py -v
python -m unittest discover -s tests
```

首条命令使用固定工具调用、临时 SQLite 和模拟回调。全量测试及下列 D.4 验收需要本地正式数据和对应清单。D.4 命令会重新写出 `reports/itops_v1/d4_release_consumption.json`；只读展示用快速开始命令。

```powershell
python scripts/itops/accept_release_loghub.py
```

### 可选复现实验（耗时，需 GPU）

训练脚本从本地缓存加载模型。请在**独立实验副本**中运行训练，并准备相应的 SFT 输入和空输出位置。v1/v2 使用固定输出路径；v3 遇到已有输出目录或报告会拒绝覆盖。四模型评测需要三版 best_adapter 以及历史 SFT 和开发集文件，结果写入新运行目录。

```powershell
python 16_train_qlora_pilot.py
python 21_train_qlora_pilot_v2.py
python 29_train_qlora_pilot_v3.py
python 30_evaluate_four_models_dev_v2_v3.py
```

下列两个入口分别演示真实模型选工具和审批后受控执行，会生成带时间戳的报告。多工具选择脚本使用源码中的 Windows 本地快照路径，复现前核对该路径；两个演示可以分别运行。

```powershell
python scripts/itops/qwen_multi_tool_selection.py
python scripts/itops/b25c_qwen_approval_execution_e2e.py
```

## 目录与技术栈

| 位置 | 内容 |
| --- | --- |
| 根目录编号 Python 脚本 | 数据构建与审计、QLoRA 训练、多版本评测 |
| `data/sft_pilot_*/`、`data/eval/` | 三版通用训练与验证对话、开发集 |
| `scripts/itops/`、`config/` | 运行时、策略、账本、后端，以及本地授权、审批与限流配置 |
| `docs/`、`tests/` | 工具契约、架构、演示指南和回归测试 |
| `checkpoints/`、`data/itops_v1/processed/` | 本地适配器与处理后的数据快照，按当前 Git 规则单独管理 |
| `data/itops_v1/manifests/`、`reports/` | 发布清单、训练和评测结果、验收证据 |

训练采用 Python、PyTorch、Hugging Face Transformers、PEFT 与 BitsAndBytes 实现 QLoRA。运行时使用 JSON Schema 校验工具调用，以 SQLite 保存审批与执行状态，以 JSON / JSONL 存放报告与逐条记录。回归使用 unittest，文档架构图使用 Mermaid。

## Limitations

- QLoRA 为小样本、单随机种子实验；未开展多随机种子统计显著性分析。有限开发集的指标无法代表公开基准或广泛泛化能力。
- ITOPS 写操作仅通过本地模拟回调验证，尚未集成真实生产 ITSM。审批演练由程序分别扮演请求者与审批者。
- D.4 验证正式脱敏快照的只读消费和内容一致性。未开展生产级并发、吞吐或延迟测试，8,000 是记录数。

D.4 的确定性日志调用走通用只读分支，不消费 SecurityGate 配额。两个方向分别使用四字段通用 SFT 目标和 ITOPS 的 name/arguments 协议及独立数据；本期未测量模型自主异常诊断，也没有跨系统 exactly-once 证据。
