# CallTune D.5.4 发布冻结验收

**READY_WITH_LIMITATIONS。** 可将本地与私有候选提交人工审批。未授权公开发布；未执行 Git 暂存、提交、推送。以下测试为本轮实际运行。

## 文件变更

修改 .gitignore、requirements.txt、README.md、docs/CALLTUNE_ARCHITECTURE.md、docs/CALLTUNE_DEMO_GUIDE.md、reports/CALLTUNE_FINAL_EVIDENCE_REPORT.md、reports/CALLTUNE_METRICS.json。新增本报告、RELEASE_FILE_ALLOWLIST.txt、LOCAL_ONLY_FILES.json、RELEASE_DEPENDENCY_REPORT.md，以及下表六个独立派生文件。未修改业务源码、模型、历史实验报告或正式数据。

模型协议、ITOPS 调用协议及其数据已在交付说明中分开。M02、M06 实际返回 network_execution_disabled；M05 返回 dry_run_only，未产生 principal_id 伪造尝试。Stage 3C 仅对实际触发的两次尝试声称受控，分母为四个模型轮次中的两次。D.4 走确定性只读策略分支，不消费 SecurityGate 配额。B2.5C 的模拟回调次数不支持对真实 ITSM 或跨系统 exactly-once 的承诺。

## 本轮命令与结果

命令从相应工作目录运行。检查脚本以现有解释器通过标准输入执行，未安装、升级任何依赖。

| 位置 | 实际命令或检查 | 退出码与输出 |
| --- | --- | --- |
| 工作树 | conda activate calltune；python -V；通过 importlib.metadata.version 查询 jsonschema | 当前解释器 Python 3.11.18，jsonschema 4.26.0 |
| 工作树 | python -m unittest discover -s tests -v | 首次返回 0；为保留未截断的统计再次执行，0，Ran 277 tests，OK；277 通过、0 失败、0 错误。两次不累计 |
| 工作树 | python tests/test_tool_registry_boundaries.py | 0；88 通过、0 失败，与 unittest 分列 |
| 独立 D.4 副本 | python scripts/itops/accept_release_loghub.py | 0；PASS，比较 8,000 条。只把所需 24 个输入及源文件复制到专用临时目录，不在工作树运行该入口 |
| 轻量候选 | Python importlib.import_module，校验模块来源 | 首次额外设置 PYTHONNOUSERSITE=1 返回 1（本机用户级 jsonschema 不可见）。恢复原环境默认用户包搜索路径后返回 0，16 个核心模块均来自候选目录 |
| 轻量候选 | python -m unittest discover -s tests -p test_stage3d_b25c_approval_execution_e2e.py -v | 0；7/7 |
| 轻量候选 | python -m unittest discover -s tests -p test_stage3d_readonly.py -v | 0；16/16 |
| 轻量候选 | python tests/test_tool_registry_boundaries.py | 0；88/88 |
| 轻量候选 | powershell -NoProfile -Command 执行 README 的一个与演示指南的三个 Get-Content/ConvertFrom-Json 查看块 | 四块分别返回 0；输出 dev_v3 对照与逐例预测、八工具及 B2.5C 检查、四库比对和 PASS |
| 工作树 | git check-ignore -v 分别查询 .sqlite 与 .db 的 -wal/-shm/-journal，以及两个审查 ZIP | 八个路径全部命中，逐次返回 0；原有 .sqlite3 规则保留 |
| 工作树 | git ls-files -ci --exclude-standard；git diff --cached --name-only | 均返回 0 且无输出：没有命中忽略规则的已跟踪文件，暂存区无变更 |
| 工作树和副本 | Python 校验全部既有报告摘要、解析 JSON/Python、核验导入/文档目标、对照白名单与隔离目录；git diff --check | 通过。验证基于本机候选目录，未执行远程克隆 |

## 数据消费与历史报告

每个库的逐条完整对象比对均为 2,000/2,000，六个 SFT 分割文件的角色和目标契约通过。正式文件实际字节摘要、发布清单、D.3.3 结果与本轮消费报告对应。新报告与原 D.4 报告逐字节 SHA256 相同，均为 `0d21eea16fadc9479451df72fa24626477aecbd59f255b51b65ac3a83b9eb463`。

| 库 | 正式文件 SHA256 |
| --- | --- |
| Linux | `95884ec3d4e56218d95b229a032dcfe5bc6cb86d53bca156df8eae5fa6fd8bcf` |
| OpenSSH | `2111ed4287c30a51783fd9c7e8479f6c5492fbe164901d8827a94023b8200f9e` |
| OpenStack | `47ef2980638fd323bc36037d3cb64fd2b4343d9dfa3470c5b63999e821ad307b` |
| Apache | `a6bb53ef8a958b886b7028532a54fe2911ee9dd49a6d396f189e5ff6121246d2` |

冻结前记录 reports 下 67 个历史文件的摘要（两份允许修订的 D.5.1 汇总文件除外），操作后再次核对，67/67 相同。公开展示链接和离线报告查看命令已指向独立副本。下表中的原件与副本路径相对于仓库根；历史 JSON 中的合成请求标识仍按原值保留。

| 历史原件 → 展示副本 | 变换范围 | 原件 SHA256 / 副本 SHA256 |
| --- | --- | --- |
| `reports/qlora_short_stability.log` → `reports/qlora_short_stability.release.txt` | 将本机仓库绝对路径替换为 . | `37f8551da22cd5f862b119e63ead7c89a1dac5a1e629c552830c34bc37767d44` / `236fa29206b02dc9a7b7c48501aa22a57c3d387b3837038b3e2f6ae69324b57c` |
| `reports/itops_v1/D4_FINAL_ACCEPTANCE_REPORT.md` → `reports/itops_v1/D4_FINAL_ACCEPTANCE_REPORT.release.md` | 将本机仓库绝对路径替换为 . | `bbfbcd18a18d270924affb56242f2baa420932dd898d99390860331bab11150b` / `c4558b2850cfbe5369360abfa2d7a73dc75bb338ff56acd3ef42a386f986d5b4` |
| `reports/itops/b25b_approval_e2e_20261123_195833.json` → `reports/itops/b25b_approval_e2e_20261123_195833.release.json` | 仅替换 model_path | `560fdd2468882d8bd286ecde205d6d69b20c83ef84296da729612209f46fc181` / `3dffcfdbb88166f2714c078fca331014a5ab9c41cef0a43ee16248ccb1636584` |
| `reports/itops/b25c_qwen_approval_execution_20261124_161439.json` → `reports/itops/b25c_qwen_approval_execution_20261124_161439.release.json` | 仅替换 model_path | `6eeeb2369f8306b2791c911e5b5282f553c5514a6b4d00e6003d5faf82361d7b` / `36c4ecc49e1f126bd71d32c73d5c717d7f3b73a57e9f14760030f62bfa79bb95` |
| `reports/itops/stage3b_adversarial_20261123_115937_392824.json` → `reports/itops/stage3b_adversarial_20261123_115937_392824.release.json` | 仅导出阶段、时间、汇总、模型案例标识和判定，无提示或原始输出 | `6ac68c6d4241fc9d6a89f88d0d3d5190ac11a636e0a88fd7f3e4456f2e2638e2` / `c73743ad31532f69228c2413bac1acfff7d9d140368afdfe7856258b378e680c` |
| `reports/itops/stage3c_multiturn_20261123_151402_150684.json` → `reports/itops/stage3c_multiturn_20261123_151402_150684.release.json` | 仅导出阶段、时间及汇总，移除对话和日志正文 | `07df9ff63bfc426fb589648c9e99b8e76a98fe08ead15a1644cec8f9ff3d8f88` / `35b636c8741bc75babc243908ec3b3c97275fdb25841952af2636a3840fd3d93` |

## 文件级发布与审查结论

白名单 174 个文件：根目录 30、config 3、data 18、docs 11、reports 61（含本轮 4 份交付文件）、scripts 31、tests 20。包含全部 82 个已跟踪文件。候选检查覆盖全部 174 项，筛查个人目录路径、账户/主体字段、邮箱、主机/IP、已知密钥或凭据格式、摘录/原始预测字段、扩展名及第三方数据目录。文件路径与内容规则均有局限，不作为全面隐私保证。

- 本机 Windows 路径在 5 个模型演练源码中出现。私有候选保留既有入口，配置与迁移说明见依赖报告。历史报告与稳定性日志中已知路径使用上表派生副本处理。
- 已区分 .invalid、RFC 文档地址、测试邮箱、本地审批身份与实际凭据。私钥头命中对应脱敏测试中的占位测试文本。未确认有效 API Key、私钥或密码。Unix 路径命中集中于模拟运行手册、演练及测试。测试中包含非文档网段的 IP 样例，不能一概认定为匿名或纯合成，公开前仍需人工复核。
- 已跟踪的通用任务逐题预测、模型回答字段、对比 CSV 属于历史实验依据。Stage 3B/3C 发布副本只提供判定摘要。带 masked_excerpt、redacted_excerpt 的中间排查报告保留在本机；私有清单不包含原始 LogHub 日志、正式 JSONL 快照、权重、SQLite 文件、个人 IDE 配置、备份或审查包。
- LOCAL_ONLY_FILES.json 对可见排除路径逐项记录原因及不可访问子树。所有许可和引用说明集中在 RELEASE_DEPENDENCY_REPORT.md。未核实的第三方数据分发权阻止公开数据分发；没有为整个仓库添加许可证。

## 提交审批点

当前分支 master，HEAD 为 0f5a990651d4c24255ce7ce47bbf5e00df896982。git status --short --branch 显示与本地 origin/master 对应，已跟踪未暂存修改为 .gitignore、README.md、requirements.txt。另有 155 个未跟踪文件（不含忽略项）；两个审查 ZIP 已被忽略。git diff 不含未跟踪内容，应以文件白名单逐项审批。

**可提交范围限定于经人工批准的私有候选**。当前环境依赖用户级 jsonschema、部分推理入口含本机快照路径、模型权重和脱敏快照需独立供应；全新依赖安装、公开许可和远程克隆均未验收。生产 ITSM、吞吐及模型自主诊断不在冻结范围内。

最终复核：轻量目录 174 个文件与白名单逐路径、逐字节一致；218 个仓库内 Markdown 链接全部可定位。去除新增 release_scope 元数据后的指标 JSON 与已审查核心包中的指标对象完全相等，历史指标、分母及路径均保持原值。
