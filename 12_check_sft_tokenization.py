
import os
import json
import math
from pathlib import Path
from statistics import mean

# 强制离线
os.environ["HF_HUB_OFFLINE"] = "1"

from transformers import AutoTokenizer


# ==========================================
# 1. 配置
# ==========================================

ROOT = Path(__file__).resolve().parent

MODEL_NAME = "Qwen/Qwen3-1.7B"

DATA_DIR = ROOT / "data" / "sft_pilot_v0"

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = REPORT_DIR / "sft_token_audit_v0.json"

EXPECTED_COUNTS = {
    "train": 160,
    "val": 40
}

IGNORE_INDEX = -100

# 暂定长度检查阈值，不进行截断
LENGTH_LIMIT = 1024


# ==========================================
# 2. 加载 Tokenizer
# ==========================================

print("========== CallTune SFT Token 检查 ==========")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    local_files_only=True
)

end_token = "<|im_end|>"
end_token_id = tokenizer.convert_tokens_to_ids(
    end_token
)

assert isinstance(end_token_id, int)
assert end_token_id >= 0

assert tokenizer.convert_ids_to_tokens(
    end_token_id
) == end_token

print("Tokenizer:", MODEL_NAME)
print("词表大小:", len(tokenizer))
print("结束标记:", end_token)
print("结束Token ID:", end_token_id)


# ==========================================
# 3. 读取数据
# ==========================================

def read_jsonl(path):

    assert path.is_file(), f"找不到文件: {path}"

    with path.open("r", encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


# ==========================================
# 4. 构造 Assistant-only SFT 样本
# ==========================================

def encode_sample(record):

    messages = record["messages"]

    assert len(messages) == 3

    assert [
        m["role"] for m in messages
    ] == ["system", "user", "assistant"]

    # 只使用System和User构造推理Prompt
    prompt_messages = messages[:2]

    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    # Assistant 正确JSON
    answer_text = messages[2]["content"]

    assert isinstance(json.loads(answer_text), dict)

    # 分别编码，确保监督边界明确
    prompt_ids = tokenizer.encode(
        prompt_text,
        add_special_tokens=False
    )

    answer_ids = tokenizer.encode(
        answer_text,
        add_special_tokens=False
    )

    assert len(prompt_ids) > 0
    assert len(answer_ids) > 0

    # 拼接完整训练序列
    input_ids = (
        prompt_ids
        + answer_ids
        + [end_token_id]
    )

    # System、User以及Assistant前缀不计算Loss
    labels = (
        [IGNORE_INDEX] * len(prompt_ids)
        + answer_ids
        + [end_token_id]
    )

    attention_mask = [1] * len(input_ids)

    assert (
        len(input_ids)
        == len(labels)
        == len(attention_mask)
    )

    # ======================================
    # 5. Loss Masking 核验
    # ======================================

    prompt_length = len(prompt_ids)

    assert all(
        x == IGNORE_INDEX
        for x in labels[:prompt_length]
    )

    assert labels[prompt_length:] == (
        answer_ids + [end_token_id]
    )

    assert input_ids[-1] == end_token_id

    assert labels[-1] == end_token_id

    supervised_count = sum(
        x != IGNORE_INDEX
        for x in labels
    )

    assert supervised_count == (
        len(answer_ids) + 1
    )

    assert supervised_count > 0

    # JSON 输出编码往返检查
    decoded_answer = tokenizer.decode(
        answer_ids,
        skip_special_tokens=False
    )

    assert decoded_answer == answer_text, (
        f"Assistant内容Token往返不一致: "
        f"{record['id']}"
    )

    # Prompt 编码也应与实际推理前缀一致
    decoded_prompt = tokenizer.decode(
        prompt_ids,
        skip_special_tokens=False
    )

    assert decoded_prompt == prompt_text, (
        f"Prompt Token往返不一致: "
        f"{record['id']}"
    )

    return {
        "id": record["id"],
        "category": record["category"],
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
        "prompt_tokens": len(prompt_ids),
        "answer_tokens": len(answer_ids),
        "total_tokens": len(input_ids),
        "supervised_tokens": supervised_count,
        "answer_text": answer_text
    }


# ==========================================
# 6. 汇总统计
# ==========================================

def percentile(values, p):

    ordered = sorted(values)

    index = max(
        0,
        math.ceil(p * len(ordered)) - 1
    )

    return ordered[index]


def summarize(samples):

    lengths = [
        x["total_tokens"]
        for x in samples
    ]

    prompt_lengths = [
        x["prompt_tokens"]
        for x in samples
    ]

    supervised_lengths = [
        x["supervised_tokens"]
        for x in samples
    ]

    over_limit = sum(
        length > LENGTH_LIMIT
        for length in lengths
    )

    return {
        "samples": len(samples),
        "min_tokens": min(lengths),
        "mean_tokens": round(mean(lengths), 2),
        "p95_tokens": percentile(lengths, 0.95),
        "max_tokens": max(lengths),
        "mean_prompt_tokens": round(
            mean(prompt_lengths), 2
        ),
        "mean_supervised_tokens": round(
            mean(supervised_lengths), 2
        ),
        "over_1024": over_limit
    }


# ==========================================
# 7. 检查 Train / Val
# ==========================================

def main():

    summaries = {}

    total_count = 0

    for split, expected_count in EXPECTED_COUNTS.items():

        path = DATA_DIR / f"{split}_messages.jsonl"

        records = read_jsonl(path)

        assert len(records) == expected_count

        samples = [
            encode_sample(record)
            for record in records
        ]

        summary = summarize(samples)

        summaries[split] = summary
        total_count += len(samples)

        print("\n" + "=" * 50)
        print(split.upper(), "Token统计")
        print("=" * 50)

        print("样本数:", summary["samples"])
        print("最短Token:", summary["min_tokens"])
        print("平均Token:", summary["mean_tokens"])
        print("P95 Token:", summary["p95_tokens"])
        print("最长Token:", summary["max_tokens"])

        print(
            "平均Prompt Token:",
            summary["mean_prompt_tokens"]
        )

        print(
            "平均监督Token:",
            summary["mean_supervised_tokens"]
        )

        print(
            "超过1024 Token的样本:",
            summary["over_1024"]
        )

        example = samples[0]

        print("\n首条样本监督检查:")
        print("样本ID:", example["id"])

        print(
            "Prompt Token:",
            example["prompt_tokens"]
        )

        print(
            "Assistant JSON Token:",
            example["answer_tokens"]
        )

        print(
            "监督Token（含结束标记）:",
            example["supervised_tokens"]
        )

        print(
            "Prompt标签全部为-100:",
            all(
                x == IGNORE_INDEX
                for x in example["labels"][
                    :example["prompt_tokens"]
                ]
            )
        )

        print(
            "Assistant标签与输入一致:",
            example["labels"][
                example["prompt_tokens"]:
            ] == example["input_ids"][
                example["prompt_tokens"]:
            ]
        )

        print(
            "Assistant监督文本:",
            example["answer_text"]
        )

    assert total_count == 200

    report = {
        "model": MODEL_NAME,
        "dataset": "sft_pilot_v0",
        "total_samples": total_count,
        "ignore_index": IGNORE_INDEX,
        "enable_thinking": False,
        "end_token": end_token,
        "end_token_id": end_token_id,
        "length_limit_checked": LENGTH_LIMIT,
        "summaries": summaries
    }

    REPORT_PATH.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        ) + "\n",
        encoding="utf-8"
    )

    print("\n========== 最终检查 ==========")
    print("数据总量:", total_count)
    print("Prompt Loss Masking: 通过")
    print("Assistant监督范围: 通过")
    print("结束Token监督: 通过")
    print("Token编码往返: 通过")
    print("本次未进行截断")

    print("\n报告:", REPORT_PATH)
    print("\n第14步检查完成！")


if __name__ == "__main__":
    main()
