
"""
ThoughtFilter-1.0
Experiment 02 — Eight-Example Inference Validation

Uses the exact prompt format and generation settings
from scripts/evaluate_thoughtfilter_three_way.py.

Does not overwrite the original evaluation results.
"""

import gc
import json
import time
from pathlib import Path
from datetime import datetime, timezone

import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from peft import PeftModel


ROOT = Path(__file__).resolve().parents[1]

MODEL_ID = "Qwen/Qwen3-4B"

ADAPTER_PATH = (
    ROOT / "model/thoughtfilter-1.0/experiment-02/final_adapter"
)

EVALUATION_PATH = (
    ROOT / "dataset/evaluation/evaluation_examples.jsonl"
)

OUTPUT_PATH = (
    ROOT / "evaluation/experiment_02_inference_validation.json"
)

MAX_NEW_TOKENS = 96

SYSTEM_PROMPT = """You are ThoughtFilter, an AI communication rewriting assistant.

Your task is to rewrite the user's message in the requested tone.

Rules:
1. Preserve the original meaning and intent.
2. Preserve the speaker's perspective and point of view.
3. Never invent facts, dates, deadlines, promises or commitments.
4. Do not remove important information or conditions.
5. Do not change a question into a statement or vice versa.
6. Follow the requested tone without changing the underlying meaning.
7. Return only the rewritten message.
8. Do not explain your changes."""


def load_evaluation_records():

    if not EVALUATION_PATH.exists():
        raise FileNotFoundError(EVALUATION_PATH)

    with EVALUATION_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    if len(records) != 8:
        raise ValueError(
            f"Expected 8 evaluation examples, found {len(records)}"
        )

    required_fields = [
        "tone",
        "context",
        "input",
        "expected_output",
    ]

    for index, record in enumerate(records, start=1):

        for field in required_fields:

            if field not in record:
                raise ValueError(
                    f"Example {index} missing field: {field}"
                )

    return records


def prepare_prompt(tokenizer, record):

    user_prompt = f"""Instruction:
Rewrite the message while preserving its original meaning.

Requested tone:
{record["tone"]}

Context:
{record["context"]}

Original message:
{record["input"]}"""

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": user_prompt,
        },
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    )


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is unavailable.")

    if not ADAPTER_PATH.exists():
        raise FileNotFoundError(ADAPTER_PATH)

    records = load_evaluation_records()

    print("\n" + "=" * 65)
    print("THOUGHTFILTER-1.0 — EXPERIMENT 02 VALIDATION")
    print("=" * 65)

    print("GPU:", torch.cuda.get_device_name(0))
    print("Evaluation examples:", len(records))
    print("Adapter:", ADAPTER_PATH)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    print("\n[1/4] Loading adapter tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        str(ADAPTER_PATH),
        trust_remote_code=True,
    )

    if tokenizer.eos_token_id is None:
        raise RuntimeError("Tokenizer EOS token is missing.")

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Tokenizer loaded.")

    print("\n[2/4] Configuring 4-bit NF4...")

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    print("\n[3/4] Loading base model...")

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=quant_config,
        dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    print("Base model loaded.")

    print("\nAttaching Experiment 02...")

    model = PeftModel.from_pretrained(
        base_model,
        str(ADAPTER_PATH),
        is_trainable=False,
    )

    model.eval()

    print("Adapter attached.")

    results = []

    total_generation_time = 0.0

    print("\n[4/4] Generating eight outputs...")

    for index, record in enumerate(records, start=1):

        encoded = prepare_prompt(tokenizer, record)

        input_ids = encoded["input_ids"].to("cuda")

        torch.cuda.synchronize()
        start_time = time.time()

        with torch.inference_mode():

            generated = model.generate(
                input_ids=input_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )

        torch.cuda.synchronize()

        elapsed = time.time() - start_time
        total_generation_time += elapsed

        new_tokens = generated[
            0,
            input_ids.shape[1]:
        ]

        answer = tokenizer.decode(
            new_tokens,
            skip_special_tokens=True,
        ).strip()

        result = {
            "example": index,
            "tone": record["tone"],
            "context": record["context"],
            "input": record["input"],
            "expected_output": record["expected_output"],
            "experiment_02_output": answer,
            "generation_time_seconds": round(elapsed, 3),
        }

        results.append(result)

        print(
            f"Example {index}/8 completed "
            f"({elapsed:.2f}s)"
        )

        del encoded, input_ids, generated, new_tokens

    peak_memory = (
        torch.cuda.max_memory_allocated(0) / 1024**3
    )

    output_data = {
        "project": "ThoughtFilter-1.0",
        "model": MODEL_ID,
        "adapter": str(ADAPTER_PATH),
        "evaluation_examples": len(results),
        "generation": {
            "max_new_tokens": MAX_NEW_TOKENS,
            "do_sample": False,
            "use_cache": True,
            "prompt_source": "scripts/evaluate_thoughtfilter_three_way.py",
        },
        "performance": {
            "total_generation_time_seconds": round(
                total_generation_time, 3
            ),
            "average_generation_time_seconds": round(
                total_generation_time / len(results), 3
            ),
            "peak_gpu_memory_gb": round(peak_memory, 3),
        },
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "results": results,
    }

    OUTPUT_PATH.write_text(
        json.dumps(
            output_data,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("EXPERIMENT 02 VALIDATION COMPLETED")
    print("=" * 65)

    print("Outputs generated:", len(results))
    print(
        "Total generation time:",
        f"{total_generation_time:.2f}s"
    )
    print(
        "Average generation time:",
        f"{total_generation_time / len(results):.2f}s"
    )
    print(f"Peak GPU allocation: {peak_memory:.2f} GB")
    print("Output:", OUTPUT_PATH)

    del model, base_model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
