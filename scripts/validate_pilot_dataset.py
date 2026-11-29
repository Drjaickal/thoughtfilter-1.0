
import json
from pathlib import Path
from collections import Counter


ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "dataset" / "raw" / "pilot_examples.jsonl"

ALLOWED_TONES = {
    "Professional",
    "Friendly",
    "Corporate",
    "Confident",
}

ALLOWED_DIFFICULTIES = {
    "easy",
    "medium",
    "hard",
}

REQUIRED_FIELDS = {
    "instruction",
    "input",
    "tone",
    "context",
    "output",
    "category",
    "difficulty",
    "source",
}


def main():

    print("\n" + "=" * 55)
    print("THOUGHTFILTER PILOT DATASET VALIDATOR")
    print("=" * 55)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    errors = []
    warnings = []
    records = []
    seen_inputs = set()

    tone_counts = Counter()
    difficulty_counts = Counter()

    with INPUT_FILE.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                errors.append(
                    f"Line {line_number}: Empty line"
                )
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError as error:
                errors.append(
                    f"Line {line_number}: Invalid JSON: {error}"
                )
                continue

            if not isinstance(record, dict):
                errors.append(
                    f"Line {line_number}: Record must be a JSON object"
                )
                continue

            records.append(record)

            missing = REQUIRED_FIELDS - record.keys()

            if missing:
                errors.append(
                    f"Line {line_number}: Missing fields: {sorted(missing)}"
                )
                continue

            for field in REQUIRED_FIELDS:

                if not isinstance(record[field], str) or not record[field].strip():
                    errors.append(
                        f"Line {line_number}: Invalid or empty field: {field}"
                    )

            tone = record["tone"]

            if tone not in ALLOWED_TONES:
                errors.append(
                    f"Line {line_number}: Invalid tone: {tone}"
                )

            difficulty = record["difficulty"]

            if difficulty not in ALLOWED_DIFFICULTIES:
                errors.append(
                    f"Line {line_number}: Invalid difficulty: {difficulty}"
                )

            tone_counts[tone] += 1
            difficulty_counts[difficulty] += 1

            if record["source"] != "original_ai_authored":
                warnings.append(
                    f"Line {line_number}: Check source provenance"
                )

            input_text = record["input"].strip().lower()

            if input_text in seen_inputs:
                errors.append(
                    f"Line {line_number}: Duplicate input"
                )

            seen_inputs.add(input_text)

    print(f"\nTotal records: {len(records)}")

    print("\nTone distribution:")

    for tone in sorted(ALLOWED_TONES):
        print(f"  {tone}: {tone_counts[tone]}")

    print("\nDifficulty distribution:")

    for difficulty in sorted(ALLOWED_DIFFICULTIES):
        print(f"  {difficulty}: {difficulty_counts[difficulty]}")

    print(f"\nErrors: {len(errors)}")
    print(f"Warnings: {len(warnings)}")

    for error in errors:
        print("ERROR:", error)

    for warning in warnings:
        print("WARNING:", warning)

    print("\n" + "=" * 55)

    if errors:
        print("RESULT: VALIDATION FAILED")
        raise SystemExit(1)

    print("RESULT: STRUCTURAL VALIDATION PASSED")
    print("NOTE: Human semantic review is still required.")

    print("=" * 55)


if __name__ == "__main__":
    main()
