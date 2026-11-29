
import json
import random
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
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_ID = "Qwen/Qwen3-4B"

DATASET_PATH = (
    ROOT / "dataset" / "processed"
    / "qwen3_sft_train.jsonl"
)

# Separate experiment directory.
# The original adapter and checkpoints remain untouched.
OUTPUT_DIR = (
    ROOT / "model" / "thoughtfilter-1.0"
    / "experiment-02"
)

CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

FINAL_ADAPTER_DIR = OUTPUT_DIR / "final_adapter"

HISTORY_PATH = OUTPUT_DIR / "training_history.json"

MAX_LENGTH = 256

LEARNING_RATE = 2e-4

GRADIENT_ACCUMULATION_STEPS = 4

EPOCHS = 1

EXPECTED_RECORDS = 72

SEED = 42

LORA_R = 8

LORA_ALPHA = 16

LORA_DROPOUT = 0.05

GRADIENT_CLIP = 0.3


# ============================================================
# 2. REPRODUCIBILITY AND GPU CHECKS
# ============================================================

random.seed(SEED)

torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA GPU is unavailable. Training cannot continue."
    )

if not DATASET_PATH.exists():
    raise FileNotFoundError(DATASET_PATH)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

print("=" * 65)
print("THOUGHTFILTER-1.0 | SECOND QLoRA EXPERIMENT")
print("=" * 65)

print("Base model:", MODEL_ID)

print("GPU:", torch.cuda.get_device_name(0))

print("Dataset:", DATASET_PATH)

print("Output directory:", OUTPUT_DIR)

print("Expected examples:", EXPECTED_RECORDS)

print("Maximum sequence length:", MAX_LENGTH)

print("Learning rate:", LEARNING_RATE)

print("Gradient accumulation:", GRADIENT_ACCUMULATION_STEPS)

print("Epochs:", EPOCHS)

print("LoRA rank:", LORA_R)

print("LoRA alpha:", LORA_ALPHA)


# ============================================================
# 3. LOAD AND VALIDATE DATASET
# ============================================================

records = []

with DATASET_PATH.open("r", encoding="utf-8") as file:

    for line_number, line in enumerate(file, start=1):

        if not line.strip():
            raise ValueError(
                f"Blank dataset line: {line_number}"
            )

        try:
            records.append(json.loads(line))

        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON at line {line_number}: {error}"
            )

if len(records) != EXPECTED_RECORDS:
    raise ValueError(
        f"Expected {EXPECTED_RECORDS} training records, "
        f"found {len(records)}"
    )

for index, record in enumerate(records, start=1):

    messages = record.get("messages")

    if not isinstance(messages, list) or len(messages) != 3:
        raise ValueError(
            f"Example {index}: expected exactly 3 messages"
        )

    expected_roles = [
        "system",
        "user",
        "assistant",
    ]

    actual_roles = [
        message.get("role")
        for message in messages
    ]

    if actual_roles != expected_roles:
        raise ValueError(
            f"Example {index}: invalid message roles"
        )

    for message in messages:

        if (
            not isinstance(message.get("content"), str)
            or not message["content"].strip()
        ):
            raise ValueError(
                f"Example {index}: invalid message content"
            )

print("\nDATASET VALIDATION")
print("-" * 65)

print("Training examples:", len(records))

print("Conversation structure: VALID")

print("Evaluation examples included: 0")


# ============================================================
# 4. LOAD TOKENIZER
# ============================================================

print("\nLoading Qwen3 tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    local_files_only=True,
)

if not tokenizer.chat_template:
    raise RuntimeError(
        "Qwen3 chat template is unavailable"
    )

if tokenizer.eos_token != "<|im_end|>":
    raise RuntimeError(
        f"Unexpected EOS token: {tokenizer.eos_token}"
    )

print("Tokenizer:", type(tokenizer).__name__)

print("EOS token:", tokenizer.eos_token)

print("EOS token ID:", tokenizer.eos_token_id)


# ============================================================
# 5. TOKEN ID EXTRACTION
# ============================================================

def extract_ids(result):

    ids = result["input_ids"]

    if hasattr(ids, "tolist"):
        ids = ids.tolist()

    if ids and isinstance(ids[0], list):
        ids = ids[0]

    return list(ids)


# ============================================================
# 6. ASSISTANT-ONLY LABEL PREPARATION
# ============================================================

training_examples = []

total_supervised_tokens = 0

maximum_length_observed = 0

print("\nPreparing assistant-only training labels...")

for index, record in enumerate(records, start=1):

    messages = record["messages"]

    # Tokenize system + user prompt.
    # This establishes the boundary for masking.
    prompt_result = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=True,
        add_generation_prompt=False,
        enable_thinking=False,
        return_dict=True,
    )

    # Tokenize the complete conversation.
    full_result = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        enable_thinking=False,
        return_dict=True,
    )

    prompt_ids = extract_ids(prompt_result)

    full_ids = extract_ids(full_result)

    # Verify prompt is an exact prefix of full conversation.
    if full_ids[:len(prompt_ids)] != prompt_ids:

        raise ValueError(
            f"Example {index}: prompt boundary mismatch"
        )

    if len(full_ids) > MAX_LENGTH:

        raise ValueError(
            f"Example {index}: {len(full_ids)} tokens exceed "
            f"MAX_LENGTH={MAX_LENGTH}"
        )

    # Only assistant tokens should contribute to the loss.
    answer_length = len(full_ids) - len(prompt_ids)

    if answer_length <= 0:

        raise ValueError(
            f"Example {index}: assistant completion is empty"
        )

    assistant_token_ids = full_ids[len(prompt_ids):]

    # Verify EOS is present in the assistant completion.
    if tokenizer.eos_token_id not in assistant_token_ids:

        raise ValueError(
            f"Example {index}: assistant EOS token missing"
        )

    # Verify that there are actual supervised tokens.
    supervised_tokens = len(assistant_token_ids)

    if supervised_tokens <= 0:

        raise ValueError(
            f"Example {index}: no supervised assistant tokens"
        )

    total_supervised_tokens += supervised_tokens

    maximum_length_observed = max(
        maximum_length_observed,
        len(full_ids),
    )

    training_examples.append({
        "input_ids": full_ids,
        "prompt_length": len(prompt_ids),
        "supervised_tokens": supervised_tokens,
    })


print("\nTOKENISATION AND LOSS-MASK VALIDATION")
print("-" * 65)

print("Validated examples:", len(training_examples))

print("Total supervised assistant tokens:", total_supervised_tokens)

print("Longest example:", maximum_length_observed)

print("Maximum sequence length:", MAX_LENGTH)

print("Prompt-prefix validation: PASSED")

print("Assistant EOS validation: PASSED")

print("Assistant-only masking boundaries: PASSED")


# ============================================================
# 7. LOAD 4-BIT NF4 MODEL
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

model.config.use_cache = False


# ============================================================
# 8. PREPARE MODEL FOR K-BIT TRAINING
# ============================================================

model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=True,
    gradient_checkpointing_kwargs={
        "use_reentrant": False,
    },
)


# ============================================================
# 9. LoRA CONFIGURATION
# ============================================================

lora_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    ],
    lora_dropout=LORA_DROPOUT,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(
    model,
    lora_config,
)

model.train()

print("\nLoRA TRAINABLE PARAMETERS")
print("-" * 65)

model.print_trainable_parameters()


# ============================================================
# 10. OPTIMIZER
# ============================================================

optimizer = bnb.optim.PagedAdamW8bit(
    model.parameters(),
    lr=LEARNING_RATE,
)


# ============================================================
# 11. TRAINING SETUP
# ============================================================

optimizer.zero_grad(set_to_none=True)

history = []

optimizer_steps = 0

pending_steps = 0

# Measure peak GPU memory from the start of training.
torch.cuda.reset_peak_memory_stats()


# ============================================================
# 12. CHECKPOINT SAVING
# ============================================================

def save_checkpoint(name):

    destination = CHECKPOINT_DIR / name

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    model.save_pretrained(destination)

    tokenizer.save_pretrained(destination)

    print(
        "Adapter checkpoint saved:",
        destination,
    )


# ============================================================
# 13. TRAINING LOOP
# ============================================================

print("\nStarting second QLoRA experiment...")

for epoch in range(EPOCHS):

    indices = list(range(len(training_examples)))

    random.shuffle(indices)

    epoch_losses = []

    for position, example_index in enumerate(
        indices,
        start=1,
    ):

        example = training_examples[example_index]

        input_ids = torch.tensor(
            [example["input_ids"]],
            dtype=torch.long,
            device="cuda",
        )

        # Clone input tokens to create labels.
        labels = input_ids.clone()

        # Mask system and user tokens.
        # Only assistant response tokens contribute to loss.
        labels[:, :example["prompt_length"]] = -100

        attention_mask = torch.ones_like(input_ids)

        # Safety check for assistant-only labels.
        supervised_count = (
            labels != -100
        ).sum().item()

        if supervised_count != example["supervised_tokens"]:

            raise RuntimeError(
                f"Example {example_index + 1}: "
                "supervised token count mismatch"
            )

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
        )

        loss = outputs.loss

        if not torch.isfinite(loss):

            raise RuntimeError(
                f"Non-finite loss at example {example_index + 1}"
            )

        epoch_losses.append(
            float(loss.detach().cpu())
        )

        # Gradient accumulation.
        (
            loss / GRADIENT_ACCUMULATION_STEPS
        ).backward()

        pending_steps += 1

        del (
            outputs,
            loss,
            input_ids,
            labels,
            attention_mask,
        )

        should_update = (
            pending_steps == GRADIENT_ACCUMULATION_STEPS
            or position == len(indices)
        )

        if should_update:

            # Correct incomplete final accumulation group.
            if pending_steps < GRADIENT_ACCUMULATION_STEPS:

                correction = (
                    GRADIENT_ACCUMULATION_STEPS
                    / pending_steps
                )

                for parameter in model.parameters():

                    if parameter.grad is not None:

                        parameter.grad.mul_(correction)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=GRADIENT_CLIP,
            )

            optimizer.step()

            optimizer.zero_grad(set_to_none=True)

            optimizer_steps += 1

            pending_steps = 0

            print(
                f"Epoch {epoch + 1} | "
                f"Example {position}/{len(indices)} | "
                f"Optimizer step {optimizer_steps} | "
                f"Loss {epoch_losses[-1]:.4f}"
            )

            # Save every four optimizer steps.
            if optimizer_steps % 4 == 0:

                save_checkpoint(
                    f"step-{optimizer_steps:04d}"
                )

        del example

    average_loss = (
        sum(epoch_losses) / len(epoch_losses)
    )

    history.append({
        "epoch": epoch + 1,
        "average_example_loss": average_loss,
        "examples": len(epoch_losses),
        "optimizer_steps": optimizer_steps,
        "total_supervised_tokens": total_supervised_tokens,
        "learning_rate": LEARNING_RATE,
    })

    print(
        f"\nEpoch {epoch + 1} average example loss: "
        f"{average_loss:.4f}"
    )


# ============================================================
# 14. SAVE FINAL ADAPTER
# ============================================================

FINAL_ADAPTER_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

model.save_pretrained(
    FINAL_ADAPTER_DIR
)

tokenizer.save_pretrained(
    FINAL_ADAPTER_DIR
)


# ============================================================
# 15. SAVE TRAINING HISTORY
# ============================================================

with HISTORY_PATH.open(
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        history,
        file,
        indent=2,
    )


# ============================================================
# 16. GPU MEMORY STATISTICS
# ============================================================

torch.cuda.synchronize()

peak_allocated = (
    torch.cuda.max_memory_allocated()
    / (1024 ** 3)
)

peak_reserved = (
    torch.cuda.max_memory_reserved()
    / (1024 ** 3)
)


# ============================================================
# 17. FINAL TRAINING REPORT
# ============================================================

print("\n" + "=" * 65)

print("THOUGHTFILTER-1.0 SECOND TRAINING COMPLETED")

print("=" * 65)

print("Training examples:", len(training_examples))

print("Total supervised tokens:", total_supervised_tokens)

print("Optimizer steps:", optimizer_steps)

print(
    "Average example loss:",
    history[-1]["average_example_loss"],
)

print(
    f"Peak GPU allocated: {peak_allocated:.2f} GB"
)

print(
    f"Peak GPU reserved: {peak_reserved:.2f} GB"
)

print("Experiment directory:", OUTPUT_DIR)

print("Final adapter:", FINAL_ADAPTER_DIR)

print("Training history:", HISTORY_PATH)

print("\nOriginal experiment remains untouched.")

print("\nRESULT: TRAINING COMPLETED SUCCESSFULLY")
