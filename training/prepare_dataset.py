
import json
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "dataset" / "raw" / "seed_examples.jsonl"
OUTPUT_FILE = PROJECT_ROOT / "dataset" / "processed" / "thought_filter_train.jsonl"


def prepare_dataset():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    processed = []
    tone_counts = Counter()

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            example = json.loads(line)

            prompt = (
                "You are ThoughtFilter, an AI communication refinement model.\n"
                "Rewrite the user's message according to the requested tone.\n"
                "Preserve the original meaning, facts, names, numbers and commitments.\n"
                "Do not invent information or add promises.\n\n"
                f"Context: {example['context']}\n"
                f"Tone: {example['tone']}\n"
                f"Instruction: {example['instruction']}\n"
                f"Original message: {example['input']}\n\n"
                "Rewritten message:"
            )

            record = {
                "prompt": prompt,
                "completion": example["output"],
                "tone": example["tone"],
                "context": example["context"],
            }

            processed.append(record)
            tone_counts[example["tone"]] += 1

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        for record in processed:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("\n========== DATASET PREPARATION REPORT ==========")
    print(f"Input examples: {len(processed)}")
    print(f"Output examples: {len(processed)}")
    print(f"Output file: {OUTPUT_FILE}")

    print("\nTone distribution:")
    for tone, count in sorted(tone_counts.items()):
        print(f"  {tone}: {count}")

    print("\nRESULT: DATASET PREPARATION COMPLETED")


if __name__ == "__main__":
    prepare_dataset()
