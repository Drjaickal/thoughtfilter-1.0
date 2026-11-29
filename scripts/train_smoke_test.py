
import gc
import json
from pathlib import Path

import torch
import bitsandbytes as bnb

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)

# ============================================================
# Configuration
# ============================================================

MODEL_ID = "Qwen/Qwen3-4B"

DATASET_PATH = Path(
    "dataset/processed/qwen3_sft_train.jsonl"
)

OUTPUT_DIR = Path("logs/smoke_test")

MAX_LENGTH = 256
LEARNING_RATE = 2e-5

assert torch.cuda.is_available(), "CUDA GPU not available"
assert DATASET_PATH.exists(), f"Dataset not found: {DATASET_PATH}"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)
torch.cuda.empty_cache()
gc.collect()

print("=" * 60)
print("THOUGHTFILTER-1.0 | QLoRA SMOKE TEST")
print("=" * 60)

print("GPU:", torch.cuda.get_device_name(0))

# ============================================================
# Load one training example
# ============================================================

with DATASET_PATH.open("r", encoding="utf-8") as f:
    record = json.loads(next(f))

messages = record["messages"]

assert messages[-1]["role"] == "assistant"
assert all(
    messages[i]["role"] in ("system", "user")
    for i in range(len(messages) - 1)
)

print("\nDataset example loaded.")
print("Number of messages:", len(messages))

# ============================================================
# Load tokenizer and construct assistant-only labels
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    local_files_only=True,
)

prompt_messages = messages[:-1]

prompt_ids = tokenizer.apply_chat_template(
    prompt_messages,
    tokenize=True,
    add_generation_prompt=False,
    enable_thinking=False,
)

full_ids = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    enable_thinking=False,
)

# Extract token IDs from BatchEncoding or plain lists.
if isinstance(prompt_ids, dict) or hasattr(prompt_ids, "data"):
    prompt_ids = prompt_ids["input_ids"]

if isinstance(full_ids, dict) or hasattr(full_ids, "data"):
    full_ids = full_ids["input_ids"]

if hasattr(prompt_ids, "tolist"):
    prompt_ids = prompt_ids.tolist()

if hasattr(full_ids, "tolist"):
    full_ids = full_ids.tolist()

# Flatten a single batch dimension if present.
if prompt_ids and isinstance(prompt_ids[0], list):
    prompt_ids = prompt_ids[0]

if full_ids and isinstance(full_ids[0], list):
    full_ids = full_ids[0]

assert full_ids[:len(prompt_ids)] == prompt_ids, (
    "Prompt boundary mismatch. Stopping safely."
)

assert len(full_ids) > len(prompt_ids), (
    "No assistant response tokens found."
)

if len(full_ids) > MAX_LENGTH:
    raise ValueError(
        f"Example has {len(full_ids)} tokens, exceeding "
        f"MAX_LENGTH={MAX_LENGTH}. Increase the limit only "
        "after reviewing GPU memory."
    )

input_ids = torch.tensor(
    [full_ids],
    dtype=torch.long,
    device="cuda",
)

labels = input_ids.clone()

# Ignore system and user tokens.
labels[:, :len(prompt_ids)] = -100

# Keep the assistant response and its end-of-turn token.
attention_mask = torch.ones_like(input_ids)

print("\nToken preparation:")
print("Prompt tokens:", len(prompt_ids))
print("Full tokens:", len(full_ids))
print("Assistant training tokens:", len(full_ids) - len(prompt_ids))
print("Maximum sequence length:", MAX_LENGTH)

# ============================================================
# Load model in 4-bit NF4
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
    torch_dtype=torch.float16,
    local_files_only=True,
    low_cpu_mem_usage=True,
)

model.config.use_cache = False

model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=True,
    gradient_checkpointing_kwargs={
        "use_reentrant": False
    },
)

# ============================================================
# Attach LoRA adapters
# ============================================================

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)
model.train()

model.print_trainable_parameters()

# ============================================================
# Optimiser
# ============================================================

optimizer = bnb.optim.PagedAdamW8bit(
    model.parameters(),
    lr=LEARNING_RATE,
)

# ============================================================
# One real training step
# ============================================================

print("\nStarting forward pass...")

torch.cuda.reset_peak_memory_stats()

optimizer.zero_grad(set_to_none=True)

outputs = model(
    input_ids=input_ids,
    attention_mask=attention_mask,
    labels=labels,
    use_cache=False,
)

loss = outputs.loss

print("Training loss:", float(loss.detach().cpu()))

if not torch.isfinite(loss):
    raise RuntimeError("Training loss is NaN or infinite.")

print("\nStarting backward pass...")
loss.backward()

print("Backward pass completed.")

# Check that trainable adapter gradients exist.
grad_count = sum(
    1
    for parameter in model.parameters()
    if parameter.requires_grad and parameter.grad is not None
)

assert grad_count > 0, "No LoRA gradients were produced."

print("Parameters with gradients:", grad_count)

print("\nPerforming optimiser step...")
optimizer.step()
optimizer.zero_grad(set_to_none=True)

print("Optimiser step completed.")

# ============================================================
# Memory report
# ============================================================

torch.cuda.synchronize()

peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 3)
reserved_memory = torch.cuda.max_memory_reserved() / (1024 ** 3)

print("\n" + "=" * 60)
print("SMOKE TEST RESULTS")
print("=" * 60)

print("Training loss:", float(loss.detach().cpu()))
print(f"Peak GPU allocated: {peak_memory:.2f} GB")
print(f"Peak GPU reserved: {reserved_memory:.2f} GB")
print("Forward pass: PASS")
print("Backward pass: PASS")
print("Optimiser step: PASS")

# Save the adapter only after a successful optimiser step.
adapter_dir = OUTPUT_DIR / "adapter"

model.save_pretrained(adapter_dir)
tokenizer.save_pretrained(adapter_dir)

print("\nAdapter saved to:", adapter_dir)
print("\nRESULT: QLoRA SMOKE TEST PASSED")
