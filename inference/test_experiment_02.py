
"""
ThoughtFilter-1.0
Experiment 02 — Standalone Inference Test

Loads Qwen3-4B in 4-bit NF4 and attaches
the trained Experiment 02 LoRA adapter.
"""

import time
import torch

from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import PeftModel


ROOT = Path(__file__).resolve().parents[1]

BASE_MODEL = "Qwen/Qwen3-4B"

ADAPTER_PATH = (
    ROOT
    / "model"
    / "thoughtfilter-1.0"
    / "experiment-02"
    / "final_adapter"
)


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    print("\n" + "=" * 65)
    print("THOUGHTFILTER-1.0 — EXPERIMENT 02 INFERENCE TEST")
    print("=" * 65)

    print("\nGPU:", torch.cuda.get_device_name(0))
    print(
        "Total VRAM:",
        round(
            torch.cuda.get_device_properties(0).total_memory
            / 1024**3,
            2,
        ),
        "GB",
    )

    if not ADAPTER_PATH.exists():
        raise FileNotFoundError(
            f"Adapter not found: {ADAPTER_PATH}"
        )

    print("\n[1/4] Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        str(ADAPTER_PATH),
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Tokenizer loaded.")

    print("\n[2/4] Configuring 4-bit NF4 quantization...")

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    print("\n[3/4] Loading base model...")

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=quantization_config,
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    print("Base model loaded.")

    print("\nAttaching Experiment 02 adapter...")

    model = PeftModel.from_pretrained(
        base_model,
        str(ADAPTER_PATH),
        is_trainable=False,
    )

    model.eval()

    print("Experiment 02 adapter attached.")

    allocated = (
        torch.cuda.memory_allocated(0) / 1024**3
    )

    reserved = (
        torch.cuda.memory_reserved(0) / 1024**3
    )

    print("\nGPU MEMORY AFTER MODEL LOADING")
    print(f"Allocated: {allocated:.2f} GB")
    print(f"Reserved:  {reserved:.2f} GB")

    print("\n[4/4] Running inference...")

    source_message = (
        "Hey, I have been waiting all day for your update. "
        "Why haven't you responded yet?"
    )

    tone = "Professional"

    messages = [
        {
            "role": "system",
            "content": (
                "You are ThoughtFilter-1.0, a communication "
                "refinement assistant. Rewrite the user's message "
                "in the requested tone while preserving its original "
                "meaning, speaker perspective, factual details, "
                "urgency and intent. Return only the rewritten message. "
                "Do not answer the message or invent new information."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Requested tone: {tone}\n\n"
                f"Message: {source_message}"
            ),
        },
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
    ).to(model.device)

    torch.cuda.synchronize()
    start_time = time.time()

    with torch.inference_mode():

        output_ids = model.generate(
            **inputs,
            max_new_tokens=96,
            do_sample=False,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    torch.cuda.synchronize()
    generation_time = time.time() - start_time

    generated_ids = output_ids[
        0, inputs["input_ids"].shape[1]:
    ]

    response = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    ).strip()

    peak_allocated = (
        torch.cuda.max_memory_allocated(0) / 1024**3
    )

    print("\n" + "=" * 65)
    print("INFERENCE RESULT")
    print("=" * 65)

    print("\nOriginal message:")
    print(source_message)

    print("\nRequested tone:")
    print(tone)

    print("\nThoughtFilter-1.0 output:")
    print(response)

    print("\nPERFORMANCE")
    print(f"Generation time: {generation_time:.2f} seconds")
    print(f"Peak GPU allocation: {peak_allocated:.2f} GB")

    print("\nInference test completed.")


if __name__ == "__main__":
    main()
