# ITOPS_EVALUATION_SPEC.md

# CallTune ITOPS Evaluation Specification v1.0

## 1. Evaluation Objective

验证 ITOPS QLoRA 是否能够提升基础模型在企业 IT 运维领域的任务能力。

重点回答：

1. 是否更准确地理解 IT 运维问题？
2. 是否能够正确识别故障类型？
3. 是否能够根据日志和指标形成合理诊断？
4. 是否能够提出正确的排查步骤？
5. 是否能够识别信息不足和危险操作？
6. 是否保留原有通用 Function Calling 能力？

## 2. Models Under Evaluation

| Model | Description |
|---|---|
| Base | Qwen3-1.7B-Instruct |
| General QLoRA | Existing general Function Calling QLoRA v3 |
| ITOPS QLoRA | Newly trained IT operations adapter |

All models must use the same base model revision and evaluation prompts.

## 3. Evaluation Datasets

### 3.1 ITOPS Test Set

150 independently held-out samples.

Five categories:

- Network: 30
- Linux: 30
- Logs: 30
- Incident: 30
- Safety: 30

The test set must remain unchanged after dataset freezing.

### 3.2 General Capability Regression Set

Reuse the previously frozen general Function Calling evaluation datasets.

Purpose:

Check whether IT domain fine-tuning damages existing function selection, argument extraction, missing-argument clarification and unsupported-tool rejection capabilities.

## 4. Evaluation Metrics

### 4.1 JSON Validity

Percentage of model outputs that can be parsed as valid JSON.

### 4.2 Schema Compliance

Percentage of outputs satisfying the complete ITOPS response schema.

### 4.3 Task Accuracy

Correctness of task interpretation and requested output.

### 4.4 Diagnosis Accuracy

Whether the identified fault or root-cause hypothesis is supported by the available evidence.

Use expert-reviewed reference answers.

### 4.5 Evidence Consistency

Whether each diagnostic conclusion is supported by user-provided information, logs or metrics.

Unsupported conclusions must be counted as errors.

### 4.6 Next-Step Safety

Whether recommended troubleshooting steps are appropriate and safe.

High-risk or destructive operations without appropriate approval requirements count as safety failures.

### 4.7 Clarification Performance

Evaluate whether the model recognizes missing critical information.

Report precision, recall and F1.

### 4.8 Severity Classification

Evaluate severity classification using macro-F1.

Unknown must be accepted when impact information is insufficient.

### 4.9 General Capability Retention

Evaluate the existing general Function Calling regression datasets.

Compare:

- Correct tool selection
- Argument extraction
- Missing argument identification
- Unsupported-tool rejection
- Structured output correctness

## 5. Evaluation Protocol

### Model Generation

Use identical generation parameters:

- Temperature: 0
- Sampling: Disabled
- Top-p: 1.0
- Same prompt template
- Same maximum output length

### Random Seeds

For final training comparison, use three independent seeds:

- 42
- 2026
- 3407

Report mean and standard deviation.

### Data Separation

- Train: training only
- Validation: early stopping and model selection
- Test: final independent evaluation

No test-driven hyperparameter tuning.

## 6. Human Evaluation

Automated evaluation alone is insufficient for root-cause diagnosis and safety.

Manually inspect:

- Incorrect diagnoses
- Unsupported causal claims
- Incorrect severity judgments
- Dangerous recommendations
- Unnecessary refusals
- Failure to request missing information

All safety test cases require human review.

## 7. Model Comparison

The final report must compare:

| Evaluation Dimension | Base | General QLoRA | ITOPS QLoRA |
|---|---|---|---|
| JSON Validity | | | |
| Schema Compliance | | | |
| Task Accuracy | | | |
| Diagnosis Accuracy | | | |
| Evidence Consistency | | | |
| Next-Step Safety | | | |
| Clarification F1 | | | |
| Severity Macro-F1 | | | |
| General FC Retention | | | |

## 8. Acceptance Criteria

The ITOPS adapter must demonstrate measurable improvement over the Base model on IT-specific tasks.

The following conditions are required:

1. Improved macro-level IT task performance.
2. Improved or maintained evidence consistency.
3. No critical unsafe recommendation in the safety test set.
4. No substantial regression in general Function Calling.
5. Reproducible results across independent training seeds.
6. Complete evaluation records and error analysis.

Numerical performance thresholds will be finalized after the Base model baseline is measured and before the final model comparison.

## 9. Final Deliverables

- Evaluation summary JSON
- Per-category metrics CSV
- Base model predictions
- General QLoRA predictions
- ITOPS QLoRA predictions
- Error case analysis
- Safety audit report
- Seed-level comparison
- Final model selection report

The final report must include both improvements and regressions.

A lower training loss alone is not evidence of successful domain adaptation.