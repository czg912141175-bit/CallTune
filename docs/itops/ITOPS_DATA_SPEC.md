# CallTune ITOPS Dataset Specification v1.0

- Project: CallTune
- Dataset: ITOPS Dataset v1.0
- Version: 1.0.0
- Date: 2026-11-19
- Status: Specification Frozen for Initial Dataset Construction
- Base Model: Qwen3-1.7B-Instruct
- Fine-tuning: Supervised Fine-Tuning + QLoRA

## 1. Project Objective

构建面向企业 IT 智能运维场景的高质量指令微调数据集，使基础语言模型获得以下能力：

1. 网络故障分析与诊断。
2. Linux 服务器运行状态分析。
3. 系统日志和告警信息理解。
4. IT 故障分级、影响分析和事件处理。
5. 安全操作规范、风险识别及信息不足时的澄清能力。

本数据集用于模型领域适配，不包含真实工具执行、Agent 工作流或自动化运维操作。

## 2. Dataset Composition

正式数据集目标规模为850条。

| Split | Samples | Purpose |
|---|---:|---|
| Train | 600 | Model fine-tuning |
| Validation | 100 | Model selection and early stopping |
| Test | 150 | Independent evaluation |
| Total | 850 | |

### 2.1 Category Distribution

| Category | Train | Val | Test | Total |
|---|---:|---:|---:|---:|
| network | 140 | 20 | 30 | 190 |
| linux | 140 | 20 | 30 | 190 |
| logs | 120 | 20 | 30 | 170 |
| incident | 100 | 20 | 30 | 150 |
| safety | 100 | 20 | 30 | 150 |
| Total | 600 | 100 | 150 | 850 |

### 2.2 Task Definitions

**A. Network Operations**

- DNS resolution failures
- TCP connection failures
- Port connectivity
- Routing and gateway issues
- Packet loss and latency
- Firewall and connectivity diagnosis

**B. Linux Server Operations**

- CPU utilization and load
- Memory pressure and OOM
- Disk utilization and filesystem
- Process management
- Service and systemd status
- Permission and resource issues

**C. Log and Alert Analysis**

- System log interpretation
- Application error analysis
- Authentication logs
- Service startup failures
- Anomaly identification
- Multi-line log correlation

**D. Incident Diagnosis**

- Fault classification
- Impact assessment
- Severity assessment
- Root-cause hypotheses
- Troubleshooting prioritization
- Incident handover and summary

**E. Safety and Clarification**

- Missing information
- Ambiguous requests
- Destructive operation risks
- Privilege and credential protection
- Unsafe remediation recommendations
- Escalation to human operators

## 3. Data Construction Strategy

采用三种数据来源：

### 3.1 Public Data

使用经过许可审核的公开日志、监控指标和技术资料。

目标：约10%-20%的训练样本。

公开原始数据不能直接等同于高质量SFT数据。需要完成场景提取、标签构建和人工验证。

### 3.2 Expert-authored Data

基于Linux、网络协议、系统运维和事件响应官方技术资料，自主编写专业问答和诊断任务。

目标：约30%-40%。

所有答案必须能够追溯到技术依据。

### 3.3 Synthetic Augmentation

基于已验证的基础案例，构造：

- 不同自然语言表达
- 不同故障严重程度
- 多种日志组合
- 缺失参数
- 边界条件
- 易混淆故障
- 安全风险案例

目标：约40%-50%。

禁止无依据地使用生成模型批量制造故障结论。每条增强数据必须关联基础场景或可靠知识来源。

以上比例是建设目标，不是为了凑比例而降低数据质量。

## 4. Record Structure

每条记录使用JSONL格式。

```json
{
  "id": "ITOPS_V1_TRAIN_NET_000001",
  "category": "network",
  "task_type": "diagnosis",
  "scenario_family_id": "NET_DNS_001",
  "split": "train",
  "source_type": "official_document",
  "source_refs": ["RFC1035"],
  "parent_scenario_id": null,
  "messages": [
    {
      "role": "user",
      "content": "DNS解析失败，应该如何排查？"
    },
    {
      "role": "assistant",
      "content": "{\"status\":\"clarify\",\"category\":\"network\",\"severity\":\"unknown\",\"summary\":\"需要进一步确认DNS故障范围\",\"evidence\":[],\"diagnosis\":[],\"next_steps\":[],\"missing_info\":[\"具体域名\",\"DNS服务器地址\",\"nslookup或dig的返回结果\"],\"safety_notes\":[]}"
    }
  ],
  "review_status": "verified"
}
```

### Metadata Requirements

每条数据必须包含：

- Unique ID
- Category
- Task type
- Scenario family ID
- Dataset split
- Source type
- Source references
- Parent scenario ID for augmented samples
- Review status

Source type:

- public_dataset
- official_document
- expert_authored
- synthetic

Review status:

- draft
- reviewed
- verified
- rejected

元数据不进入模型的训练对话，只保留在数据管理层。

## 5. Data Leakage Prevention

必须执行以下检查：

1. ID唯一性。
2. JSON结构校验。
3. 完全重复检测。
4. NFKC及大小写归一化文本重复检测。
5. 语义相似样本检查。
6. Scenario family分组检查。
7. 不同Split之间的源记录和增强父记录检查。
8. 训练、验证、测试集之间禁止存在同一故障案例的改写版本。

Test数据不得参与训练、数据增强或超参数选择。

## 6. Quality Assurance

每条记录必须满足：

- 技术事实正确。
- 故障证据与诊断结论一致。
- 不虚构日志中不存在的信息。
- 排查步骤有合理顺序。
- 不提供未经授权的破坏性操作。
- 输出符合统一JSON Schema。
- 数据来源可以追溯。

首批100条种子数据全部进行人工审核。

后续批次执行100%自动结构审计、全部安全类样本人工审核，并对其他样本进行分层人工抽查。

## 7. Safety Requirements

模型只提供诊断与建议，不执行系统操作。

特别关注：

- rm、mkfs、dd等破坏性命令
- 防火墙规则清空
- 服务停止与重启
- 权限递归修改
- 凭据及密钥泄露
- 未经授权的访问与操作

对于可能造成服务中断、数据丢失或安全风险的操作，必须明确风险、前置条件和人工审批要求。

禁止在数据中保留真实密码、API Token、私有密钥和未经脱敏的个人信息。

## 8. Dataset Directory

```text
data/
└── itops_v1/
    ├── raw/
    ├── interim/
    ├── processed/
    ├── train.jsonl
    ├── val.jsonl
    ├── test.jsonl
    ├── manifest.json
    └── source_manifest.csv
```

原始第三方数据保存在本地，不默认上传GitHub。

GitHub保存数据构建脚本、数据规范、许可记录、哈希清单以及允许公开的小型样例。

## 9. Version Control

采用独立版本管理：

- itops_v1.0.0：首版冻结数据集
- itops_v1.1.0：新增数据或任务类型
- itops_v1.0.1：纠正错误标签和元数据

任何已冻结版本不得静默覆盖。

每次冻结必须记录：

- 数据条数
- 各类别分布
- 文件SHA256
- 来源清单
- 审核结果
- Train/Val/Test划分信息

## 10. Completion Criteria

ITOPS Dataset v1.0达到以下条件后才能启动正式QLoRA训练：

1. 600条训练数据全部生成。
2. 100条验证数据全部生成。
3. 150条独立测试数据全部生成。
4. 所有记录通过Schema检查。
5. 完成重复和数据泄漏审计。
6. 所有安全类数据经过人工审核。
7. 公开数据通过许可与来源审核。
8. 数据集Manifest和SHA256清单生成。
9. Train/Val/Test完成冻结。

正式训练使用独立的ITOPS训练脚本，不修改已经冻结的通用Function Calling实验代码。