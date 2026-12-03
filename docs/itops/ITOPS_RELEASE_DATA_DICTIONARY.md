# CallTune ITOPS Release Data Dictionary

- Status: **PASS**
- Records: **8000**
- Unique field paths: **56**

Missing, null, empty string, empty object and empty array are distinct states.

| Field path | Layer | Coverage | Types | Presence by dataset | Null / empty states |
|---|---|---:|---|---|---|
| `$` | record root | 4/4 | object | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | none reported |
| `$.anomaly_label` | normalized top-level | 4/4 | null | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | Linux: null=2000; OpenSSH: null=2000; OpenStack: null=2000; Apache: null=2000 |
| `$.attributes` | normalized top-level | 4/4 | object | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | Linux: empty_object=2000; OpenSSH: empty_object=2000; Apache: empty_object=2000 |
| `$.attributes.client_ip` | attributes | 1/4 | string | Linux: absent; OpenSSH: absent; OpenStack: 1017/2000; Apache: absent | none reported |
| `$.attributes.http_method` | attributes | 1/4 | string | Linux: absent; OpenSSH: absent; OpenStack: 1017/2000; Apache: absent | none reported |
| `$.attributes.http_status` | attributes | 1/4 | integer | Linux: absent; OpenSSH: absent; OpenStack: 1017/2000; Apache: absent | none reported |
| `$.attributes.http_version` | attributes | 1/4 | string | Linux: absent; OpenSSH: absent; OpenStack: 1017/2000; Apache: absent | none reported |
| `$.attributes.latency_seconds` | attributes | 1/4 | number | Linux: absent; OpenSSH: absent; OpenStack: 1017/2000; Apache: absent | none reported |
| `$.attributes.log_record` | attributes | 1/4 | string | Linux: absent; OpenSSH: absent; OpenStack: 2000/2000; Apache: absent | none reported |
| `$.attributes.request_id` | attributes | 1/4 | string | Linux: absent; OpenSSH: absent; OpenStack: 1845/2000; Apache: absent | none reported |
| `$.attributes.request_path` | attributes | 1/4 | string | Linux: absent; OpenSSH: absent; OpenStack: 1017/2000; Apache: absent | none reported |
| `$.attributes.response_bytes` | attributes | 1/4 | integer | Linux: absent; OpenSSH: absent; OpenStack: 1017/2000; Apache: absent | none reported |
| `$.attributes.source_context` | attributes | 1/4 | string | Linux: absent; OpenSSH: absent; OpenStack: 2000/2000; Apache: absent | none reported |
| `$.component` | normalized top-level | 4/4 | null, string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | Apache: null=2000 |
| `$.content` | normalized top-level | 4/4 | string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | none reported |
| `$.event_id` | normalized top-level | 4/4 | string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | none reported |
| `$.event_template` | normalized top-level | 4/4 | string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | none reported |
| `$.event_type` | normalized top-level | 4/4 | null | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | Linux: null=2000; OpenSSH: null=2000; OpenStack: null=2000; Apache: null=2000 |
| `$.evidence` | normalized top-level | 4/4 | array | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | Linux: empty_array=2000; OpenSSH: empty_array=2000; OpenStack: empty_array=2000; Apache: empty_array=2000 |
| `$.host` | normalized top-level | 4/4 | null, string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | OpenStack: null=2000; Apache: null=2000 |
| `$.label_confidence` | normalized top-level | 4/4 | null | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | Linux: null=2000; OpenSSH: null=2000; OpenStack: null=2000; Apache: null=2000 |
| `$.label_source` | normalized top-level | 4/4 | string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | none reported |
| `$.line_id` | normalized top-level | 4/4 | integer | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | none reported |
| `$.pid` | normalized top-level | 4/4 | integer, null | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | Linux: null=151; Apache: null=2000 |
| `$.process` | normalized top-level | 4/4 | null, string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | Linux: null=151; OpenStack: null=2000; Apache: null=2000 |
| `$.raw_log` | normalized top-level | 4/4 | string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | none reported |
| `$.record_id` | normalized top-level | 4/4 | string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | none reported |
| `$.root_cause` | normalized top-level | 4/4 | null | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | Linux: null=2000; OpenSSH: null=2000; OpenStack: null=2000; Apache: null=2000 |
| `$.schema_version` | normalized top-level | 4/4 | string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | none reported |
| `$.security_signal` | normalized top-level | 4/4 | null | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | Linux: null=2000; OpenSSH: null=2000; OpenStack: null=2000; Apache: null=2000 |
| `$.service` | normalized top-level | 4/4 | null, string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | Linux: null=151; Apache: null=2000 |
| `$.severity` | normalized top-level | 4/4 | null, string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | Linux: null=2000; OpenSSH: null=2000 |
| `$.source` | normalized top-level | 4/4 | string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | none reported |
| `$.source_dataset` | normalized top-level | 4/4 | string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | none reported |
| `$.source_fields` | normalized top-level | 4/4 | object | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | none reported |
| `$.source_fields.ADDR` | source_fields | 1/4 | string | Linux: absent; OpenSSH: absent; OpenStack: 2000/2000; Apache: absent | none reported |
| `$.source_fields.Component` | source_fields | 3/4 | string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: absent | none reported |
| `$.source_fields.Content` | source_fields | 4/4 | string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | none reported |
| `$.source_fields.Date` | source_fields | 3/4 | string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: absent | none reported |
| `$.source_fields.Day` | source_fields | 1/4 | string | Linux: absent; OpenSSH: 2000/2000; OpenStack: absent; Apache: absent | none reported |
| `$.source_fields.EventId` | source_fields | 4/4 | string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | none reported |
| `$.source_fields.EventTemplate` | source_fields | 4/4 | string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | none reported |
| `$.source_fields.Level` | source_fields | 3/4 | string | Linux: 2000/2000; OpenSSH: absent; OpenStack: 2000/2000; Apache: 2000/2000 | none reported |
| `$.source_fields.LineId` | source_fields | 4/4 | string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | none reported |
| `$.source_fields.Logrecord` | source_fields | 1/4 | string | Linux: absent; OpenSSH: absent; OpenStack: 2000/2000; Apache: absent | none reported |
| `$.source_fields.Month` | source_fields | 1/4 | string | Linux: 2000/2000; OpenSSH: absent; OpenStack: absent; Apache: absent | none reported |
| `$.source_fields.PID` | source_fields | 1/4 | string | Linux: 2000/2000; OpenSSH: absent; OpenStack: absent; Apache: absent | Linux: empty_string=151 |
| `$.source_fields.Pid` | source_fields | 2/4 | string | Linux: absent; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: absent | none reported |
| `$.source_fields.Time` | source_fields | 4/4 | string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | none reported |
| `$.source_file` | normalized top-level | 4/4 | string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | none reported |
| `$.source_structured_file` | normalized top-level | 4/4 | string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | none reported |
| `$.source_templates_file` | normalized top-level | 4/4 | string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | none reported |
| `$.timestamp` | normalized top-level | 4/4 | null, string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | Linux: null=2000; OpenSSH: null=2000 |
| `$.timestamp_precision` | normalized top-level | 4/4 | string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | none reported |
| `$.timestamp_raw` | normalized top-level | 4/4 | string | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | none reported |
| `$.timestamp_year_missing` | normalized top-level | 4/4 | boolean | Linux: 2000/2000; OpenSSH: 2000/2000; OpenStack: 2000/2000; Apache: 2000/2000 | none reported |

## Coverage

- Shared by all four datasets: 37
- Shared by two or three datasets: 4
- Dataset-specific: 15
