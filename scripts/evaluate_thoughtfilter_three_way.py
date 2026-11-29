
import gc
import json
from pathlib import Path

import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import PeftModel


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_ID = "Qwen/Qwen3-4B"

EXPERIMENT_01_ADAPTER = (
    ROOT / "model/thoughtfilter-1.0/final_adapter"
)

EXPERIMENT_02_ADAPTER = (
    ROOT / "model/thoughtfilter-1.0/experiment-02/final_adapter"
)

EVALUATION_PATH = (
    ROOT / "dataset/evaluation/evaluation_examples.jsonl"
)

OUTPUT_PATH = (
    ROOT / "evaluation/thoughtfilter_three_way_comparison.json"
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


# ============================================================
# VALIDATION
# ============================================================

def validate_environment():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is unavailable.")

    required_paths = [
        EXPERIMENT_01_ADAPTER,
        EXPERIMENT_02_ADAPTER,
        EVALUATION_PATH,
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(path)

    required_adapter_files = [
        "adapter_config.json",
        "adapter_model.safetensors",
    ]

    for adapter_dir in [
        EXPERIMENT_01_ADAPTER,
        EXPERIMENT_02_ADAPTER,
    ]:
        for filename in required_adapter_files:
            file_path = adapter_dir / filename

            if not file_path.exists():
                raise FileNotFoundError(file_path)


validate_environment()

with EVALUATION_PATH.open("r", encoding="utf-8") as f:
    evaluation_records = [
        json.loads(line)
        for line in f
        if line.strip()
    ]

if len(evaluation_records) != 8:
    raise ValueError(
        f"Expected 8 evaluation examples, "
        f"found {len(evaluation_records)}"
    )

print("=" * 70)
print("THOUGHTFILTER-1.0 | THREE-WAY EVALUATION")
print("=" * 70)

print("GPU:", torch.cuda.get_device_name(0))
print("Evaluation examples:", len(evaluation_records))
print("Experiment 01:", EXPERIMENT_01_ADAPTER)
print("Experiment 02:", EXPERIMENT_02_ADAPTER)


# ============================================================
# TOKENIZER
# ============================================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    local_files_only=True,
)

if tokenizer.eos_token_id is None:
    raise RuntimeError("Tokenizer EOS token is missing.")

if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token


# ============================================================
# PREPARE EVALUATION PROMPTS
# ============================================================

prepared = []

for index, record in enumerate(evaluation_records, start=1):

    required_fields = [
        "tone",
        "context",
        "input",
        "expected_output",
    ]

    for field in required_fields:
        if field not in record:
            raise ValueError(
                f"Example {index} is missing field: {field}"
            )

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

    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    )

    input_ids = encoded["input_ids"]

    if not isinstance(input_ids, torch.Tensor):
        input_ids = torch.tensor(
            input_ids,
            dtype=torch.long,
        )

    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)

    prepared.append({
        "index": index,
        "record": record,
        "input_ids": input_ids,
    })

print("Prompt preparation: PASSED")


# ============================================================
# GENERATION FUNCTION
# ============================================================

def generate_outputs(current_model, model_label):

    current_model.eval()

    outputs = []

    print("\n" + "-" * 65)
    print("GENERATING:", model_label)
    print("-" * 65)

    for item in prepared:

        input_ids = item["input_ids"].to("cuda")

        with torch.inference_mode():

            generated = current_model.generate(
                input_ids=input_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )

        new_tokens = generated[
            0,
            input_ids.shape[1]:
        ]

        answer = tokenizer.decode(
            new_tokens,
            skip_special_tokens=True,
        ).strip()

        outputs.append(answer)

        print(
            f'Example {item["index"]}/8 completed.'
        )

        del input_ids, generated, new_tokens

    return outputs


# ============================================================
# LOAD BASE MODEL
# ============================================================

print("\nLoading Qwen3-4B in 4-bit NF4...")

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=quant_config,
    device_map={"": 0},
    dtype=torch.float16,
    local_files_only=True,
    low_cpu_mem_usage=True,
)

model.config.use_cache = True
model.eval()

torch.cuda.reset_peak_memory_stats()


# ============================================================
# 1. BASE QWEN3-4B
# ============================================================

base_outputs = generate_outputs(
    model,
    "BASE QWEN3-4B",
)

torch.cuda.empty_cache()


# ============================================================
# 2. EXPERIMENT 01
# ============================================================

print("\nLoading Experiment 01 adapter...")

model = PeftModel.from_pretrained(
    model,
    str(EXPERIMENT_01_ADAPTER),
    adapter_name="experiment_01",
    is_trainable=False,
)

model.set_adapter("experiment_01")
model.eval()

experiment_01_outputs = generate_outputs(
    model,
    "THOUGHTFILTER EXPERIMENT 01",
)

torch.cuda.empty_cache()


# ============================================================
# 3. EXPERIMENT 02
# ============================================================

print("\nLoading Experiment 02 adapter...")

model.load_adapter(
    str(EXPERIMENT_02_ADAPTER),
    adapter_name="experiment_02",
    is_trainable=False,
)

model.set_adapter("experiment_02")
model.eval()

experiment_02_outputs = generate_outputs(
    model,
    "THOUGHTFILTER EXPERIMENT 02",
)

torch.cuda.empty_cache()


# ============================================================
# SAVE THREE-WAY COMPARISON
# ============================================================

results = []

for index, item in enumerate(prepared):

    record = item["record"]

    results.append({
        "example": index + 1,
        "tone": record["tone"],
        "context": record["context"],
        "input": record["input"],
        "expected_output": record["expected_output"],

        "base_qwen3_output": base_outputs[index],

        "experiment_01_output": (
            experiment_01_outputs[index]
        ),

        "experiment_02_output": (
            experiment_02_outputs[index]
        ),
    })


comparison = {
    "model": MODEL_ID,
    "evaluation_examples": len(results),
    "generation": {
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "evaluation_set": str(EVALUATION_PATH),
    },
    "results": results,
}

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

with OUTPUT_PATH.open("w", encoding="utf-8") as f:

    json.dump(
        comparison,
        f,
        indent=2,
        ensure_ascii=False,
    )


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("THREE-WAY EVALUATION RESULTS")
print("=" * 70)

for result in results:

    print(f'\nEXAMPLE {result["example"]}')
    print("Tone:", result["tone"])
    print("Original:", result["input"])
    print("Expected:", result["expected_output"])

    print(
        "BASE:",
        result["base_qwen3_output"],
    )

    print(
        "EXPERIMENT 01:",
        result["experiment_01_output"],
    )

    print(
        "EXPERIMENT 02:",
        result["experiment_02_output"],
    )


torch.cuda.synchronize()

peak_memory = (
    torch.cuda.max_memory_allocated()
    / (1024 ** 3)
)

print("\n" + "=" * 70)
print("THREE-WAY EVALUATION COMPLETED")
print("=" * 70)

print("Examples evaluated:", len(results))
print(f"Peak GPU allocated: {peak_memory:.2f} GB")
print("Output:", OUTPUT_PATH)

print("\nRESULT: EVALUATION COMPLETED SUCCESSFULLY")

# Cleanup
del model
gc.collect()
torch.cuda.empty_cache()
