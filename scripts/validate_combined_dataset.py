
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "dataset/processed/thought_filter_train_v2.jsonl"

REQUIRED_FIELDS = {
    "instruction",
    "input",
    "tone",
    "context",
    "output",
    "dataset_source",
}

VALID_TONES = {
    "Professional",
    "Friendly",
    "Corporate",
    "Confident",
}


def main():
    records = []
    errors = []

    print("\nTHOUGHTFILTER-1.0")
    print("COMBINED DATASET VALIDATION")
    print("=" * 45)

    with DATASET.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                record = json.loads(line)
                records.append(record)
            except json.JSONDecodeError as error:
                errors.append(
                    f"Line {line_number}: Invalid JSON: {error}"
                )

    seen = set()
    source_counts = Counter()
    tone_counts = Counter()

    for index, record in enumerate(records, start=1):

        missing = REQUIRED_FIELDS - record.keys()

        if missing:
            errors.append(
                f"Record {index}: Missing fields {missing}"
            )

        for field in REQUIRED_FIELDS:
            if field in record and (
                not isinstance(record[field], str)
                or not record[field].strip()
            ):
                errors.append(
                    f"Record {index}: Invalid {field}"
                )

        if record.get("tone") not in VALID_TONES:
            errors.append(
                f"Record {index}: Invalid tone"
            )

        key = (
            record.get("input", "").strip().lower(),
            record.get("tone", "").strip().lower(),
        )

        if key in seen:
            errors.append(
                f"Record {index}: Duplicate input/tone"
            )

        seen.add(key)

        source_counts[record.get("dataset_source")] += 1
        tone_counts[record.get("tone")] += 1

        source = record.get("dataset_source")

        if source == "human_reviewed_pilot":
            metadata = record.get("review_metadata", {})

            if metadata.get("review_status") != "human_approved":
                errors.append(
                    f"Record {index}: Pilot approval missing"
                )

            if not isinstance(metadata.get("review_score"), int):
                errors.append(
                    f"Record {index}: Invalid review score"
                )

            if metadata.get("review_score") not in range(11):
                errors.append(
                    f"Record {index}: Review score out of range"
                )

        elif source == "seed":
            if "review_metadata" in record:
                errors.append(
                    f"Record {index}: Unexpected seed review metadata"
                )
        else:
            errors.append(
                f"Record {index}: Unknown dataset source"
            )

    print("\nVALIDATION SUMMARY")
    print("-" * 45)
    print("Total records:", len(records))
    print("Source distribution:", dict(source_counts))
    print("Tone distribution:", dict(tone_counts))
    print("Errors:", len(errors))

    if len(records) != 32:
        errors.append("Expected exactly 32 records.")

    if source_counts != Counter({
        "seed": 12,
        "human_reviewed_pilot": 20,
    }):
        errors.append("Unexpected source distribution.")

    if errors:
        for error in errors:
            print("[ERROR]", error)

        print("\nRESULT: VALIDATION FAILED")
        return

    print("\nRESULT: VALIDATION PASSED")
    print("Combined dataset is structurally valid.")


if __name__ == "__main__":
    main()
