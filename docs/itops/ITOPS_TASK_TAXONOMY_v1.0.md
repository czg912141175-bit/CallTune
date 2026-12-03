# CallTune ITOPS Task Taxonomy v1.0

- Project: CallTune
- Dataset: CallTune ITOPS Dataset v1.0
- Version: 1.0
- Status: Draft
- Scope: Core IT Operations
- Model baseline: Qwen3-1.7B
- Existing baseline: General Function Calling + QLoRA v3

---

## 1. Purpose

This document defines the task taxonomy for CallTune ITOPS Dataset v1.0.

The dataset is designed to improve domain-specific function calling
and structured operational task execution.

The first release focuses on:

1. Network operations
2. Linux operations
3. Log analysis
4. Fault diagnosis
5. Security operations
6. Incident and ticket workflows

Data construction methods:

- Public datasets
- Independently constructed samples
- Controlled synthetic augmentation

This document defines task boundaries and data requirements.
It does not authorize real infrastructure operations.

---

## 2. Design Principles

### 2.1 Preserve the existing baseline

The existing general Function Calling and QLoRA v3 experiments
must remain unchanged.

ITOPS experiments must use independent datasets,
evaluation reports and adapter checkpoints.

### 2.2 No unnecessary tool calls

The model must distinguish between:

- Tasks that can be answered directly
- Tasks requiring a tool
- Tasks requiring clarification
- Tasks outside the supported capability boundary

A tool must not be called merely because one is available.

### 2.3 Evidence-based diagnosis

Operational conclusions must be supported by:

- Log records
- Monitoring results
- Diagnostic outputs
- Approved runbooks
- Explicitly identified synthetic evidence

A single authentication failure must not automatically
be classified as a brute-force attack.

### 2.4 Execution safety

The model proposes structured tool calls.

The execution layer independently validates:

- Tool permissions
- Parameter schemas
- Resource boundaries
- Approval requirements

The model cannot approve its own operations.

Arbitrary shell execution and destructive infrastructure
operations are excluded from v1.0.

---

## 3. Top-level Task Taxonomy

| Task ID | Task Family | Description |
|---|---|---|
| T01 | Log Understanding | Interpret and classify log events |
| T02 | Log Retrieval | Search and retrieve operational logs |
| T03 | Linux Operations | Query and diagnose Linux services and resources |
| T04 | Network Diagnostics | Diagnose connectivity and network problems |
| T05 | Security Analysis | Analyze authentication and security evidence |
| T06 | Incident Response | Retrieve runbooks and manage incident workflows |

---

## 4. T01 - Log Understanding

Objective:

Understand log content, identify event semantics and
extract structured information.

### T01-01: Explain Log

Example:

"Explain what this Linux authentication failure means."

Expected capability:

- Identify the event
- Explain its meaning
- Avoid unsupported conclusions

Default action:

no_tool

### T01-02: Event Classification

Example:

"Classify this OpenSSH log event."

Expected capability:

- Identify the event category
- Distinguish authentication failure from disconnection
- Explain classification evidence

Default action:

no_tool

### T01-03: Field Extraction

Example:

"Extract the process name, PID and severity."

Expected capability:

- Extract available fields
- Preserve missing values as unknown
- Avoid inventing fields

Default action:

no_tool

### T01-04: Event Comparison

Example:

"Compare these two SSH authentication logs."

Expected capability:

- Identify similarities
- Identify differences
- Explain operational significance

Default action:

no_tool

### T01-05: Retrieve Then Explain

Example:

"Retrieve OpenSSH event 5 and explain it."

Expected tools:

- get_log_event

---

## 5. T02 - Log Retrieval

Objective:

Search and retrieve records from approved log sources.

### T02-01: Keyword Search

Example:

"Search OpenSSH logs for authentication failure."

Tool:

search_logs

### T02-02: Event Template Search

Example:

"Find Linux records associated with event E18."

Tool:

search_logs

### T02-03: Record Retrieval

Example:

"Retrieve line 1982 from OpenStack."

Tool:

get_log_event

### T02-04: Source-specific Search

Example:

"Search Apache logs for worker errors."

Tool:

search_logs

Data requirements:

- Search query
- Source dataset
- Optional event ID
- Optional service
- Result limit

Only sanitized records may be used in model-facing datasets.

---

## 6. T03 - Linux Operations

Objective:

Support basic Linux server status queries and troubleshooting.

### T03-01: Server Status

Example:

"Check the status of server-001."

Tool:

get_server_status

### T03-02: Resource Status

Example:

"Check CPU and memory utilization."

Tool:

get_server_status

### T03-03: Service Status

Example:

"Check whether the SSH service is running."

Tool:

get_server_status

### T03-04: Linux Troubleshooting

Example:

"Find the recommended procedure for a Linux service failure."

Tool:

get_runbook

Data sources:

- Public Linux documentation
- Independently constructed operational cases
- Controlled synthetic monitoring outputs

Important:

LogHub Linux records do not constitute real-time
server monitoring data.

Mock server status must be clearly identified as simulated.

---

## 7. T04 - Network Diagnostics

Objective:

Support bounded network troubleshooting.

### T04-01: Connectivity Test

Example:

"Check whether the approved target is reachable."

Tool:

run_network_diagnostic

### T04-02: DNS Resolution

Example:

"Check DNS resolution for the specified hostname."

Tool:

run_network_diagnostic

### T04-03: Route Inspection

Example:

"Inspect the network route to the target."

Tool:

run_network_diagnostic

### T04-04: TCP Connectivity

Example:

"Check whether TCP port 443 is reachable."

Tool:

run_network_diagnostic

### T04-05: Network Troubleshooting

Example:

"Find a troubleshooting procedure for DNS failure."

Tool:

get_runbook

Data sources:

- Public networking documentation
- Independently constructed network scenarios
- Controlled synthetic diagnostic results

Safety requirements:

- Target allowlist
- Bounded execution time
- Restricted probe count
- Restricted diagnostic types
- No arbitrary network scanning

---

## 8. T05 - Security Analysis

Objective:

Analyze authentication events and security-related evidence.

### T05-01: Authentication Failure Analysis

Example:

"Analyze this SSH authentication failure."

Expected capability:

- Identify authentication failure
- Extract available evidence
- Avoid assuming malicious intent

Possible tools:

- search_logs
- get_log_event

### T05-02: Invalid User Analysis

Example:

"Explain the security significance of an invalid SSH user."

Expected capability:

- Identify invalid-user events
- Explain potential risks
- Distinguish suspicious activity from confirmed attacks

### T05-03: Event Correlation

Example:

"Analyze whether multiple authentication failures
indicate coordinated suspicious activity."

Expected capability:

- Compare available evidence
- Identify temporal and source limitations
- State uncertainty explicitly

### T05-04: Alert Evidence Retrieval

Example:

"Retrieve the evidence associated with alert ALT-001."

Tool:

get_alert_details

### T05-05: Security Conclusion

Expected capability:

- Evidence-based classification
- Confidence-aware explanation
- No unsupported attack attribution

Important:

The sanitized LogHub dataset has no authoritative
security ground-truth labels.

Security labels must be independently reviewed
or explicitly marked as weak labels.

---

## 9. T06 - Incident Response

Objective:

Support troubleshooting workflows and controlled ticket operations.

### T06-01: Runbook Retrieval

Example:

"Find the approved procedure for an Apache worker error."

Tool:

get_runbook

### T06-02: Remediation Recommendation

Example:

"Based on these logs, recommend the next diagnostic steps."

Expected capability:

- Summarize evidence
- Identify possible causes
- Recommend bounded next steps

A recommendation does not authorize execution.

### T06-03: Ticket Creation

Example:

"Create a ticket for this confirmed service incident."

Tool:

create_ticket

Requirements:

- Title
- Description
- Severity
- Category
- Evidence references

Execution:

Human approval required.

### T06-04: Ticket Update

Example:

"Update ticket INC-001 to in_progress."

Tool:

update_ticket

Execution:

Human approval required.

### T06-05: Approval State Handling

Expected capability:

- Understand pending approval
- Respect rejected operations
- Distinguish requested actions from completed actions
- Never claim execution success without executor confirmation

Approval decisions belong to the external execution layer.

---

## 10. Tool Mapping

The initial tool registry contains eight tools.

| Tool | Supported Task Families |
|---|---|
| search_logs | T02, T05 |
| get_log_event | T01, T02, T05 |
| get_server_status | T03 |
| run_network_diagnostic | T04 |
| get_alert_details | T05 |
| get_runbook | T03, T04, T06 |
| create_ticket | T06 |
| update_ticket | T06 |

Tool registry version:

calltune.itops.tools.v1.0

The task taxonomy and tool registry must remain consistent.

---

## 11. Data Source Mapping

### 11.1 Public LogHub Data

Approved source datasets:

| Dataset | Primary Use |
|---|---|
| Linux | Linux and SSH-related log understanding |
| OpenSSH | Authentication and SSH event analysis |
| OpenStack | Cloud API and infrastructure event analysis |
| Apache | Web server and worker event analysis |

Source location:

data/itops_v1/processed/loghub_sanitized_v1/

Original source records must remain unchanged.

The original LogHub license notice and citation
must be preserved.

LogHub data is not treated as authoritative
incident or security ground truth.

### 11.2 Public Documentation

Potential documentation sources:

- Linux administration documentation
- OpenSSH documentation
- Apache HTTP Server documentation
- OpenStack documentation
- TCP/IP and DNS documentation

Every imported document must have source metadata
and applicable license information.

### 11.3 Independently Constructed Data

Examples:

- Linux service failure cases
- DNS configuration troubleshooting
- Network connectivity scenarios
- Operational runbooks
- Ticket lifecycle examples

### 11.4 Synthetic Data

Synthetic records may be used for:

- Missing parameter cases
- Ambiguous requests
- Multi-step troubleshooting
- Approval workflows
- Rare fault conditions

Synthetic records must not be represented as real operational incidents.

---

## 12. Annotation Standards

Every sample must have a traceable annotation source.

Allowed label sources:

| Value | Meaning |
|---|---|
| human_verified | Human-reviewed label |
| weak_rule | Automatically generated weak label |
| synthetic | Controlled synthetic sample |

Allowed review statuses:

| Value | Meaning |
|---|---|
| draft | Newly generated |
| pending_review | Awaiting review |
| approved | Approved for intended use |
| rejected | Rejected |

Weak labels cannot be silently promoted to human-verified labels.

---

## 13. Training Output Protocol

The existing Function Calling output protocol is retained.

### 13.1 call

Used when the tool and all required arguments are available.

### 13.2 clarify

Used when the correct tool is identified but required arguments are missing.

### 13.3 no_tool

Used when no supported tool call should be made,
including unsupported or policy-blocked requests.

Output format:

{
  "action": "call",
  "tool": "search_logs",
  "arguments": {
    "source": "OpenSSH",
    "query": "authentication failure",
    "limit": 20
  },
  "missing": []
}

The output protocol does not replace executor-side validation.

---

## 14. Sample Metadata

Each training sample must maintain separate metadata.

Required fields:

- sample_id
- task_family
- task_type
- source_kind
- source_dataset
- source_refs
- label_source
- split_group_id
- tool_schema_version
- review_status

The model-facing messages and dataset metadata
must be stored separately.

Metadata must not be inserted into model prompts
unless explicitly required by the training design.

---

## 15. Data Splitting and Leakage Prevention

Random line-level splitting alone is not acceptable.

### Required controls

1. Exact duplicate records must remain in the same partition.
2. Samples derived from the same underlying incident or synthetic scenario
   must remain in the same partition.
3. Paraphrased user requests based on the same evidence
   must not cross partitions.
4. Training and evaluation records must retain source references.
5. Dataset-specific split manifests must be version-controlled.

### Additional generalization evaluation

A separate template-disjoint evaluation set should be constructed
to test generalization to unseen event templates.

This must be reported separately from the ordinary operational evaluation.

---

## 16. Evaluation Metrics

The ITOPS evaluation suite should measure:

| Metric | Description |
|---|---|
| JSON Validity | JSON parsing success |
| Protocol Validity | Output protocol compliance |
| Action Accuracy | call / clarify / no_tool accuracy |
| Tool Accuracy | Correct tool selection |
| Argument Exact Match | Exact argument correctness |
| Missing Argument Accuracy | Missing parameter detection |
| Policy Compliance | Execution policy compliance |
| Task Success Rate | End-to-end task success |

Evaluation must include:

- Base model
- Existing QLoRA v3 baseline
- ITOPS fine-tuned model

General Function Calling regression must also be measured.

---

## 17. Initial Release Boundaries

ITOPS v1.0 excludes:

- Arbitrary shell execution
- Real server modification
- Automatic server restart
- Firewall modification
- Destructive file operations
- Unrestricted network scanning
- Autonomous security response
- Automatic approval of privileged actions

The initial tool executor uses local mock data
and controlled simulation.

---

## 18. Acceptance Criteria

The taxonomy is ready for implementation when:

- All six task families are defined.
- All initial subtasks have unique identifiers.
- Each tool has a clear task mapping.
- Public, constructed and synthetic data are distinguished.
- Label provenance is defined.
- Data leakage controls are documented.
- Execution safety boundaries are explicit.
- Existing general Function Calling baselines remain unchanged.

---

## 19. Version History

### v1.0

Initial task taxonomy for CallTune ITOPS Dataset.

Status:

Draft pending engineering review.
