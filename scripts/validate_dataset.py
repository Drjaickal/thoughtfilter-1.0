
import json
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_FILE = PROJECT_ROOT / "dataset" / "raw" / "seed_examples.jsonl"

REQUIRED_FIELDS = {
    "instruction",
    "input",
    "tone",
    "context",
    "output",
}

ALLOWED_TONES = {
    "Professional",
    "Friendly",
    "Corporate",
    "Confident",
}


def validate_dataset():
    if not DATASET_FILE.exists():
        print(f"ERROR: Dataset not found: {DATASET_FILE}")
        return False

    valid_examples = []
    errors = []
    seen_examples = set()

    with DATASET_FILE.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                errors.append(f"Line {line_number}: Empty line")
                continue

            try:
                example = json.loads(line)
            except json.JSONDecodeError as error:
                errors.append(
                    f"Line {line_number}: Invalid JSON - {error.msg}"
                )
                continue

            if not isinstance(example, dict):
                errors.append(
                    f"Line {line_number}: Each example must be a JSON object"
                )
                continue

            missing_fields = REQUIRED_FIELDS - example.keys()

            if missing_fields:
                errors.append(
                    f"Line {line_number}: Missing fields {sorted(missing_fields)}"
                )
                continue

            empty_fields = [
                field
                for field in REQUIRED_FIELDS
                if not isinstance(example[field], str)
                or not example[field].strip()
            ]

            if empty_fields:
                errors.append(
                    f"Line {line_number}: Empty or invalid fields {empty_fields}"
                )
                continue

            if example["tone"] not in ALLOWED_TONES:
                errors.append(
                    f"Line {line_number}: Unsupported tone '{example['tone']}'"
                )
                continue

            duplicate_key = (
                example["input"].strip().casefold(),
                example["tone"].strip().casefold(),
            )

            if duplicate_key in seen_examples:
                errors.append(
                    f"Line {line_number}: Duplicate input and tone"
                )
                continue

            seen_examples.add(duplicate_key)
            valid_examples.append(example)

    tone_counts = Counter(
        example["tone"] for example in valid_examples
    )

    print("\n========== THOUGHT FILTER DATASET REPORT ==========")
    print(f"Dataset file: {DATASET_FILE}")
    print(f"Total valid examples: {len(valid_examples)}")
    print(f"Total errors: {len(errors)}")

    print("\nTone distribution:")
    for tone, count in sorted(tone_counts.items()):
        print(f"  {tone}: {count}")

    if errors:
        print("\nValidation errors:")
        for error in errors:
            print(f"  - {error}")

    print("\n===================================================")

    if errors:
        print("RESULT: VALIDATION FAILED")
        return False

    print("RESULT: VALIDATION PASSED")
    return True


if __name__ == "__main__":
    success = validate_dataset()
    raise SystemExit(0 if success else 1)
