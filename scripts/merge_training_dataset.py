
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

SEED_FILE = ROOT / "dataset/raw/seed_examples.jsonl"
PILOT_FILE = ROOT / "dataset/processed/pilot_accepted.jsonl"
TARGETED_FILE = (
    ROOT / "dataset/processed/thoughtfilter_targeted_40_approved.jsonl"
)

# Preserve v2. Generate a new expanded dataset.
OUTPUT_FILE = (
    ROOT / "dataset/processed/thought_filter_train_v3.jsonl"
)


def load_jsonl(path):
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path.name}, "
                    f"line {line_number}: {error}"
                )

    return records


def validate_record(item, index, source):
    required_fields = ["input", "output", "tone"]

    for field in required_fields:
        if not isinstance(item.get(field), str) or not item[field].strip():
            raise ValueError(
                f"Invalid {field!r} in {source}, record {index}"
            )


def main():
    print("\nTHOUGHTFILTER-1.0")
    print("EXPANDED TRAINING DATASET MERGER")
    print("=" * 50)

    seed = load_jsonl(SEED_FILE)
    pilot = load_jsonl(PILOT_FILE)
    targeted = load_jsonl(TARGETED_FILE)

    print("Seed examples:", len(seed))
    print("Approved pilot examples:", len(pilot))
    print("Approved targeted examples:", len(targeted))

    if len(seed) != 12:
        raise ValueError(
            f"Expected 12 seed examples, found {len(seed)}"
        )

    if len(pilot) != 20:
        raise ValueError(
            f"Expected 20 pilot examples, found {len(pilot)}"
        )

    if len(targeted) != 40:
        raise ValueError(
            f"Expected 40 targeted examples, found {len(targeted)}"
        )

    combined = []

    # 1. Preserve original seed examples.
    for index, item in enumerate(seed, start=1):
        validate_record(item, index, "seed")

        record = dict(item)
        record["dataset_source"] = "seed"
        combined.append(record)

    # 2. Include only human-approved pilot examples.
    for index, item in enumerate(pilot, start=1):
        validate_record(item, index, "pilot")

        if item.get("review_metadata", {}).get(
            "review_status"
        ) != "human_approved":
            raise ValueError(
                f"Unapproved pilot record detected: {index}"
            )

        record = dict(item)
        record["dataset_source"] = "human_reviewed_pilot"
        combined.append(record)

    # 3. Include only the 40 approved targeted examples.
    expected_categories = {
        "question_preservation": 8,
        "speaker_perspective_preservation": 8,
        "no_invented_facts_or_context": 8,
        "urgency_preservation": 8,
        "gratitude_preservation": 8,
    }

    category_counts = Counter()

    for index, item in enumerate(targeted, start=1):
        validate_record(item, index, "targeted")

        if item.get("review_status") != "human_approved":
            raise ValueError(
                f"Unapproved targeted record detected: {index}"
            )

        if not item.get("id"):
            raise ValueError(
                f"Missing targeted example ID: {index}"
            )

        category = item.get("category")

        if category not in expected_categories:
            raise ValueError(
                f"Unexpected category in targeted record {index}: "
                f"{category}"
            )

        category_counts[category] += 1

        record = dict(item)
        record["dataset_source"] = "human_approved_targeted"
        combined.append(record)

    # 4. Verify category distribution.
    if dict(category_counts) != expected_categories:
        raise ValueError(
            "Targeted category distribution mismatch.\n"
            f"Expected: {expected_categories}\n"
            f"Actual: {dict(category_counts)}"
        )

    # 5. Check duplicate input + tone combinations.
    seen = set()

    for index, item in enumerate(combined, start=1):
        key = (
            item["input"].strip().lower(),
            item["tone"].strip().lower()
        )

        if key in seen:
            raise ValueError(
                f"Duplicate input/tone combination at record {index}: "
                f"{item['input']}"
            )

        seen.add(key)

    # 6. Calculate dataset statistics.
    tone_counts = Counter(
        item["tone"] for item in combined
    )

    source_counts = Counter(
        item["dataset_source"] for item in combined
    )

    if len(combined) != 72:
        raise ValueError(
            f"Expected 72 training examples, found {len(combined)}"
        )

    # 7. Save expanded dataset.
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        for item in combined:
            file.write(
                json.dumps(item, ensure_ascii=False) + "\n"
            )

    # 8. Reload and verify saved output.
    saved_records = load_jsonl(OUTPUT_FILE)

    if len(saved_records) != 72:
        raise ValueError(
            "Saved dataset verification failed."
        )

    print("\nMERGE SUMMARY")
    print("-" * 50)
    print("Total examples:", len(saved_records))
    print("Source distribution:", dict(source_counts))
    print("Tone distribution:", dict(tone_counts))
    print("Targeted category distribution:", dict(category_counts))
    print("Duplicates: 0")
    print("Evaluation examples included: 0")
    print("\nRESULT: MERGE SUCCESSFUL")
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
