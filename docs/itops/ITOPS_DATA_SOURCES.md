# ITOPS_DATA_SOURCES.md

# CallTune ITOPS Public Data Source Research

- Project: CallTune
- Dataset: ITOPS Dataset v1.0
- Research Date: 2026-11-19
- Status: Preliminary Source Screening
- Scope: Network / Linux / Logs / Incident / Safety

## 1. Research Principles

公开数据源必须满足：

1. 来源明确，可以追溯到原始发布者。
2. 能够确认数据集的内容与实际用途。
3. 可以核实下载条件及许可。
4. 能够用于当前IT运维任务。
5. 不包含未经处理的敏感信息。
6. 能够转换为具有正确标签的SFT样本。

特别注意：

Publicly Accessible 不等于 Freely Redistributable。

代码仓库的许可证也不必然覆盖仓库中引用的第三方数据。

## 2. P0 Sources

### 2.1 LogHub

Official URL:

https://github.com/logpai/loghub

Jieming Zhu, Shilin He, Pinjia He, Jinyang Liu, Michael R. Lyu, "Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics," ISSRE 2023. [官方引文](https://github.com/logpai/loghub/blob/master/CITATION)

本项目 Git 仓库不包含 LogHub 原始日志和正式脱敏日志快照。请从上游仓库自行获取数据，并遵守其研究或学术用途、引用及在数据副本中保留许可声明的要求。[官方许可](https://github.com/logpai/loghub/blob/master/LICENSE)

Purpose:

System log analysis and anomaly understanding.

Candidate subsets:

| Dataset | Primary Domain | Proposed Usage |
|---|---|---|
| HDFS | Distributed system | Log anomaly analysis |
| BGL | System logs | Anomaly and alert interpretation |
| OpenStack | Infrastructure | Service and infrastructure log analysis |
| Linux | Operating system | Linux log interpretation |
| Hadoop | Distributed system | Service failure analysis |
| Spark | Distributed computing | Application log analysis |
| Zookeeper | Distributed coordination | Service state analysis |
| OpenSSH | Authentication | Authentication event analysis |
| Apache | Web service | Service error analysis |

Selection policy:

1. Prioritize Linux, OpenStack, OpenSSH and Apache for initial inspection.
2. Evaluate HDFS and BGL as additional anomaly-analysis sources.
3. Do not assume every dataset contains ground-truth labels.
4. Inspect original label files and their mapping granularity.
5. Preserve source record IDs where available.
6. Perform sensitive-information inspection before processing.

Important limitation:

HDFS and BGL are commonly used in log anomaly detection research, but their system contexts differ from ordinary enterprise IT operations.

Their labels must not automatically be interpreted as root-cause labels.

Decision: P0 candidate. Individual subset license and provenance review required.

### 2.2 LogHub-2.0

Official URL:

https://github.com/logpai/loghub-2.0

Purpose:

Additional system-log coverage.

Proposed usage:

- Expand log formats.
- Increase service diversity.
- Test generalization across log templates.
- Identify unseen event patterns.

Decision: P1. Evaluate after initial LogHub inspection.

### 2.3 Linux Official Documentation

Sources:

- https://docs.kernel.org/
- https://www.freedesktop.org/software/systemd/man/
- https://documentation.ubuntu.com/server/

Target knowledge:

- CPU and memory management
- Process and service management
- Filesystem and storage
- Systemd
- Linux system logging
- Network configuration
- System troubleshooting

Proposed usage:

Generate original question-answer pairs based on verified technical documentation.

Do not copy large sections of copyrighted documentation into the dataset.

Decision: P0.

### 2.4 IETF RFC

Official URL:

https://www.rfc-editor.org/

Important references:

| RFC | Topic |
|---|---|
| RFC 1034 | DNS Concepts |
| RFC 1035 | DNS Implementation |
| RFC 9293 | TCP |
| RFC 8200 | IPv6 |
| RFC 4271 | BGP-4 |
| RFC 2328 | OSPF Version 2 |

Proposed usage:

- DNS diagnosis
- TCP connection analysis
- Network protocol interpretation
- IPv6 troubleshooting
- Routing knowledge

Reference and attribution policy:

https://trustee.ietf.org/license-info/

Use RFCs as technical references and generate original diagnostic tasks. Do not reproduce complete RFC texts.

Decision: P0.

### 2.5 NIST Incident Response

Official URL:

https://csrc.nist.gov/pubs/sp/800/61/r3/final

Reference:

NIST SP 800-61 Revision 3.

Proposed usage:

- Incident response
- Incident prioritization
- Risk assessment
- Escalation
- Incident handling and recovery

Decision: P0.

## 3. P1 Sources

### 3.1 Server Machine Dataset (SMD)

Repository:

https://github.com/NetManAIOps/OmniAnomaly

Data type:

Multivariate server telemetry.

Proposed usage:

- Server resource anomaly scenarios
- CPU and memory metric interpretation
- Abnormal operating-state identification

Limitations:

SMD is not a text-based log dataset.

Metric labels do not automatically provide the root cause of an anomaly.

Use only when metric definitions, label semantics and data usage rights are verified.

Decision: P1 supplementary data.

### 3.2 Numenta Anomaly Benchmark

Repository:

https://github.com/numenta/NAB

Data type:

Time-series anomaly benchmark.

Proposed usage:

- Metric anomaly interpretation
- Time-dependent abnormality
- Threshold and trend reasoning

Limitations:

The benchmark contains multiple types of time series, not all of which represent enterprise server operations.

Do not treat all records as IT operational data.

Decision: P1 supplementary data.

### 3.3 MITRE ATT&CK

Official website:

https://attack.mitre.org/

STIX repository:

https://github.com/mitre-attack/attack-stix-data

Proposed usage:

- Security event understanding
- Adversarial behavior recognition
- Security log interpretation
- Safe response recommendations

Limitations:

ATT&CK is a knowledge base of adversary tactics and techniques, not a general-purpose IT troubleshooting dataset.

Check the current data license and attribution requirements before redistribution.

Decision: P1.

### 3.4 CISA Known Exploited Vulnerabilities

Official website:

https://www.cisa.gov/known-exploited-vulnerabilities-catalog

JSON feed:

https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json

Proposed usage:

- Vulnerability context
- Known exploitation status
- Security risk assessment
- Incident prioritization

Preserve the snapshot date because the catalog changes over time.

Decision: P1.

### 3.5 OpenTelemetry Demo

Repository:

https://github.com/open-telemetry/opentelemetry-demo

Data type:

Demonstration telemetry, including logs, metrics and traces.

Proposed usage:

- Construct controlled multi-signal fault scenarios.
- Generate correlated log and metric examples.
- Create reproducible synthetic troubleshooting cases.

Important:

This is demonstration data, not evidence of real enterprise incidents.

Decision: P1 synthetic data source.

## 4. Sources Not Included in Initial Dataset

### 4.1 CIC-IDS2017 / CSE-CIC-IDS2018

Official source:

https://www.unb.ca/cic/datasets/ids-2017.html

Reason for exclusion:

These datasets primarily target intrusion detection and network traffic classification.

They do not directly represent general enterprise network troubleshooting.

They may be reconsidered for a future security-focused extension.

### 4.2 CAIDA / MAWI Traffic Archives

Sources:

- https://www.caida.org/catalog/datasets/
- https://mawi.wide.ad.jp/mawi/

Reason for exclusion:

- Packet-level processing is more complex.
- Privacy and data-use conditions require review.
- Converting packet traces into reliable SFT diagnoses is difficult.
- Ground-truth root-cause labels may be unavailable.

Decision: Not included in v1.0.

## 5. Source Acceptance Workflow

Every source must pass the following process.

Step 1: Source identification

Record the official URL, publisher, dataset name and publication information.

Step 2: License inspection

Check:

- LICENSE
- README
- Original paper
- Individual dataset terms
- Redistribution requirements
- Attribution requirements

Step 3: Data inspection

Record:

- File formats
- Data volume
- Record counts
- Available labels
- Label definitions
- Data collection context

Step 4: Privacy inspection

Check for:

- Passwords
- Tokens
- Private keys
- Personal identifiers
- Internal hostnames
- Sensitive IP addresses

Step 5: Technical suitability

Determine whether the source can support:

- Network diagnosis
- Linux diagnosis
- Log interpretation
- Incident analysis
- Safety training

Step 6: Approval

Only sources with completed provenance, licensing and privacy checks can enter the formal dataset.

## 6. Source Manifest Fields

Each source must be recorded in source_manifest.csv.

Required fields:

- source_id
- source_name
- publisher
- official_url
- dataset_version
- access_date
- source_type
- license_name
- license_url
- redistribution_allowed
- commercial_use_allowed
- attribution_required
- privacy_review_status
- technical_review_status
- local_file_path
- sha256
- approval_status

Approval status:

- candidate
- inspected
- license_pending
- approved
- rejected

Do not change a source to approved until its license and data suitability have been checked.

## 7. Initial Source Acquisition Priority

| Priority | Source | Action |
|---|---|---|
| P0 | LogHub | Inspect selected subsets |
| P0 | Linux Documentation | Build knowledge-grounded samples |
| P0 | IETF RFC | Build network troubleshooting samples |
| P0 | NIST SP 800-61r3 | Build incident response samples |
| P1 | LogHub-2.0 | Evaluate additional logs |
| P1 | SMD | Inspect metric data |
| P1 | NAB | Evaluate metric anomaly examples |
| P1 | MITRE ATT&CK | Build security understanding examples |
| P1 | CISA KEV | Enrich vulnerability scenarios |
| P1 | OpenTelemetry Demo | Construct reproducible synthetic scenarios |

## 8. Research Conclusion

The recommended first-round source combination is:

1. LogHub for system log data.
2. Linux official documentation for server operations knowledge.
3. IETF RFCs for network protocol knowledge.
4. NIST for incident response and safety procedures.
5. Controlled synthetic scenarios for missing information and difficult boundary conditions.

The first dataset should prioritize data quality, traceability and technical correctness rather than maximizing raw download volume.

No third-party dataset is considered license-cleared until its actual source terms have been inspected.