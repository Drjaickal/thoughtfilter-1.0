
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
# Configuration
# ============================================================

MODEL_ID = "Qwen/Qwen3-4B"

ADAPTER_DIR = Path(
    "model/thoughtfilter-1.0/final_adapter"
)

EVALUATION_PATH = Path(
    "dataset/evaluation/evaluation_examples.jsonl"
)

OUTPUT_DIR = Path("evaluation")
OUTPUT_PATH = OUTPUT_DIR / "thoughtfilter_comparison.json"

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
# Validate files
# ============================================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is unavailable.")

if not ADAPTER_DIR.exists():
    raise FileNotFoundError(ADAPTER_DIR)

if not EVALUATION_PATH.exists():
    raise FileNotFoundError(EVALUATION_PATH)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with EVALUATION_PATH.open("r", encoding="utf-8") as f:
    evaluation_records = [
        json.loads(line)
        for line in f if line.strip()
    ]

if len(evaluation_records) != 8:
    raise ValueError(
        f"Expected 8 evaluation examples, "
        f"found {len(evaluation_records)}"
    )

print("=" * 65)
print("THOUGHTFILTER-1.0 | BASE VS FINE-TUNED EVALUATION")
print("=" * 65)

print("GPU:", torch.cuda.get_device_name(0))
print("Evaluation examples:", len(evaluation_records))

# ============================================================
# Load tokenizer
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    local_files_only=True,
)

# ============================================================
# Prepare prompts
# ============================================================

prepared = []

for index, record in enumerate(evaluation_records, start=1):

    user_prompt = f"""Instruction:
Rewrite the message while preserving its original meaning.

Requested tone:
{record["tone"]}

Context:
{record["context"]}

Original message:
{record["input"]}"""

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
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
        input_ids = torch.tensor(input_ids, dtype=torch.long)

    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)

    prepared.append({
        "index": index,
        "record": record,
        "input_ids": input_ids,
    })

print("Prompt preparation: PASSED")

# ============================================================
# Load Qwen3-4B in 4-bit
# ============================================================

print("\nLoading base model...")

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

# ============================================================
# Generation helper
# ============================================================

def generate_outputs(current_model, model_label):

    current_model.eval()
    outputs = []

    print(f"\nGenerating: {model_label}")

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

        new_tokens = generated[0, input_ids.shape[1]:]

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
# Baseline generation
# ============================================================

baseline_outputs = generate_outputs(
    model,
    "BASE QWEN3-4B",
)

torch.cuda.empty_cache()

# ============================================================
# Attach trained ThoughtFilter adapter
# ============================================================

print("\nLoading ThoughtFilter-1.0 adapter...")

model = PeftModel.from_pretrained(
    model,
    str(ADAPTER_DIR),
    is_trainable=False,
)

model.eval()

print("Adapter loaded successfully.")

# ============================================================
# Fine-tuned generation
# ============================================================

fine_tuned_outputs = generate_outputs(
    model,
    "THOUGHTFILTER-1.0",
)

# ============================================================
# Save comparison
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
        "baseline_output": baseline_outputs[index],
        "thoughtfilter_output": fine_tuned_outputs[index],
    })

with OUTPUT_PATH.open("w", encoding="utf-8") as f:
    json.dump(
        results,
        f,
        indent=2,
        ensure_ascii=False,
    )

# ============================================================
# Display results
# ============================================================

print("\n" + "=" * 65)
print("EVALUATION COMPARISON")
print("=" * 65)

for result in results:

    print(f'\nEXAMPLE {result["example"]}')
    print("Tone:", result["tone"])
    print("Original:", result["input"])
    print("Expected:", result["expected_output"])
    print("BASELINE:", result["baseline_output"])
    print("THOUGHTFILTER:", result["thoughtfilter_output"])

torch.cuda.synchronize()

peak_memory = (
    torch.cuda.max_memory_allocated() / (1024 ** 3)
)

print("\n" + "=" * 65)
print("EVALUATION GENERATION COMPLETED")
print("=" * 65)

print("Examples evaluated:", len(results))
print(f"Peak GPU allocated: {peak_memory:.2f} GB")
print("Comparison file:", OUTPUT_PATH)
