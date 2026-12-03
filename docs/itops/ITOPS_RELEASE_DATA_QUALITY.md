# CallTune ITOPS Release Data Quality Acceptance

**Status: PASS**

- Datasets: 4; total records: 8000; expected: 2,000 per dataset.

## Dataset integrity

| Dataset | Records | Field paths | Missing-field paths | Null/empty fields | SHA256 |
|---|---:|---:|---:|---:|---|
| Linux | 2000 | 42 | 0 | 13 | `95884ec3d4e56218d95b229a032dcfe5bc6cb86d53bca156df8eae5fa6fd8bcf` |
| OpenSSH | 2000 | 41 | 0 | 9 | `2111ed4287c30a51783fd9c7e8479f6c5492fbe164901d8827a94023b8200f9e` |
| OpenStack | 2000 | 53 | 8 | 8 | `47ef2980638fd323bc36037d3cb64fd2b4343d9dfa3470c5b63999e821ad307b` |
| Apache | 2000 | 38 | 0 | 12 | `a6bb53ef8a958b886b7028532a54fe2911ee9dd49a6d396f189e5ff6121246d2` |

## Sanitization

- Modified records: 4016
- IPv4 replacements: 13966
- Email replacements: 0

## Schema

- Unique field paths: 56
- Shared / partial / dataset-specific: 37 / 4 / 15
- Type variation fields: 0

## OpenStack HTTP

- HTTP: 1017; non-HTTP: 983
- Partial HTTP: 0
- Unexpected HTTP fields: 0

## Acceptance checks

- [x] `prior_safety_audit_pass`
- [x] `prior_linkage_audit_pass`
- [x] `prior_delta_audit_pass`
- [x] `prior_replay_audit_pass`
- [x] `prior_structure_audit_pass`
- [x] `prior_schema_audit_pass`
- [x] `prior_completeness_audit_pass`
- [x] `prior_http_audit_pass`
- [x] `embedded_external_manifest_equal`
- [x] `release_security_scan_pass`
- [x] `release_structure_scan_pass`
- [x] `safety_manifest_equality`
- [x] `openstack_http_coverage`
- [x] `all_datasets_total_8000`
- [x] `schema_type_variations_zero`
- [x] `field_coverage_matches_prior_review`

## Limitations

- This validates release structure, schema, completeness evidence, sanitization and hash lineage.
- It does not establish anomaly-label correctness, root-cause correctness or model performance.
- No missing values were imputed; no labels or root causes were invented.

## Change boundary

- Source and release data modified: NO
- Model inference / network operations: NO
- Git staging / commits: NO
