# D.5.4 私有交付候选：依赖与分发边界

白名单逐行记录仓库相对路径，供人工审批。其范围为本地正式交付与私有仓库；公开分发需要单独授权。清单由 Git 已跟踪文件、整棵可枚举工作树、运行入口、导入和证据引用共同确定。已有索引中的 19 项实验与 76 个历史证据文件保持原口径。

## 可运行的入口

| 入口 | 必备内容 | 验证方式 |
| --- | --- | --- |
| 离线报告演示 | README、演示指南、四模型 summary、dev_v3 逐条预测、选工具报告、审批发布副本、D.4 消费报告 | 从隔离目录执行四个 PowerShell 报告查看块 |
| 只读或审批运行时 | tool_runtime、policy_engine、authorization、security_gate、rate_limiter、编排器及后端；v1.1 注册表、授权与限流配置 | 核心模块实际导入，模拟后端 16 项测试 |
| 审批后执行 | approval_runtime_adapter、approval_service、approval_ledger、execution_runtime_adapter、execution_ledger，以及 config/approval_config_v1.json | B2.5C 临时 SQLite 与模拟回调，7 项确定性测试 |
| 注册表 | docs/itops/itops_tools_v1.1.json、tests/test_tool_registry_boundaries.py | 独立脚本内 88 项检查 |
| 正式日志验收 | accept_release_loghub、release_loghub_backend、两份完整性依据、26_build_sft_pilot_v1_2.py 和六个 SFT 分割文件 | 额外提供四个已验收 JSONL 后运行；测试 test_release_loghub_backend.py 同样依赖快照 |
| 通用训练及解码 | 编号构建、审计、训练和评测脚本，通用工具协议、SFT 和开发集；模型及三个 best_adapter 由本机提供 | 本次只核查入口与依赖，不运行训练或模型推理 |

静态检查按 AST 解析项目 Python 文件，交叉检查本地 import 与对应模块的候选资格。D.4 使用 runpy 读取既有样本校验函数，已单独纳入数字开头的脚本。B2.5C 复用 b25b_approval_e2e；B2.5B 的本地模型定位可读 CALLTUNE_QWEN_MODEL_PATH，也会检查两个历史 smoke 脚本的模型路径。二者均随候选保留。八工具和 Stage 3B/3C 等入口仍含本机模型快照常量，迁移时需核对 MODEL_PATH 或脚本中本地快照定位。没有改模型或解码参数。

## 依赖环境

当前解释器为 calltune 的 Python 3.11.18。requirements.txt 新增 jsonschema==4.26.0，其余固定版本沿用原文件。导入测试显示本机该包位于 Python 用户级 site-packages；额外禁止用户级包时找不到 jsonschema。使用现有环境的正常模块搜索路径可通过隔离测试。新机器须在目标环境安装完整 requirements；本次未验证全新环境的依赖安装。轻量目录清除 PYTHONPATH，对核心模块的 __file__ 逐项确认来自该目录。

## 历史资产和许可

- 仓库根目录及已跟踪文件中未发现为 CallTune 整体授权的 LICENSE。当前清单不能作为公开开源授权。
- Qwen/Qwen3-1.7B 官方模型卡标注 Apache-2.0。依赖和模型由使用者分别取得，本轮不分发权重、分词器、生成的 Adapter 或第三方软件包。[官方模型卡](https://huggingface.co/Qwen/Qwen3-1.7B)
- LogHub 对研究或学术用途提供数据，要求保留许可说明、引用仓库并在适用时引用 Zhu 等的 ISSRE 2023 论文。未确认四个子集在本项目公开分发场景中的全部权利；冻结候选排除原始文件、中间数据与正式脱敏快照，仅提供项目代码、清单和质量汇总。脱敏不会授予分发权。[LogHub 许可](https://raw.githubusercontent.com/logpai/loghub/master/LICENSE) · [正式引文](https://raw.githubusercontent.com/logpai/loghub/master/CITATION)
- 本地目录权限阻止枚举 data/itops_v1/release_source/loghub 整棵子树，该子树按路径整体排除。其余可枚举的排除项逐文件见 LOCAL_ONLY_FILES.json，覆盖备份、审查 ZIP、开发工具文件、缓存、旧补丁/预检和中间审查资料。缓存数量为冻结时点值。正式报告引用的三个 Adapter 保留本机路径，标记 local-only artifact。
- 所有已跟踪文件亦在私有候选范围内，包含通用 Function Calling 预测 JSONL 与对照 CSV。另有源码中的本机路径、合成审批主体、文档网络地址，以及测试中的非文档网段 IP 字面量。私有候选保留夹具与历史证据；这些材料不得未经单独审阅直接作为公开资产。
