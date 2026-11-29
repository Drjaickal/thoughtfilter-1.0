
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PILOT_FILE = PROJECT_ROOT / "dataset" / "raw" / "pilot_examples.jsonl"
REVIEW_FILE = PROJECT_ROOT / "dataset" / "raw" / "pilot_review.json"
OUTPUT_FILE = PROJECT_ROOT / "dataset" / "processed" / "pilot_accepted.jsonl"

REQUIRED_SCORE_KEYS = {
    "meaning_preservation",
    "perspective_preservation",
    "factual_consistency",
    "tone_accuracy",
    "commitment_preservation",
}

VALID_TONES = {"Professional", "Friendly", "Corporate", "Confident"}


def load_jsonl(path):
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                raise ValueError(f"Blank line at {path.name}:{line_number}")

            records.append(json.loads(line))

    return records


def main():
    errors = []

    print("\nTHOUGHTFILTER-1.0")
    print("PILOT REVIEW VALIDATION")
    print("=" * 45)

    if not PILOT_FILE.exists():
        raise FileNotFoundError(PILOT_FILE)

    if not REVIEW_FILE.exists():
        raise FileNotFoundError(
            f"Review file missing: {REVIEW_FILE}"
        )

    pilot_records = load_jsonl(PILOT_FILE)

    with REVIEW_FILE.open("r", encoding="utf-8") as file:
        review_data = json.load(file)

    reviews = review_data.get("reviews", {})

    print(f"Pilot examples: {len(pilot_records)}")
    print(f"Review records: {len(reviews)}")

    if len(pilot_records) != 20:
        errors.append("Expected exactly 20 pilot examples.")

    if len(reviews) != len(pilot_records):
        errors.append("Pilot and review record counts differ.")

    if review_data.get("review_status") != "completed":
        errors.append("Review status is not completed.")

    if len(reviews) != 20:
        errors.append("Expected exactly 20 review records.")

    accepted_records = []

    for index, pilot in enumerate(pilot_records, start=1):
        review = reviews.get(str(index))

        if review is None:
            errors.append(f"Missing review for example {index}.")
            continue

        # Verify source-to-review matching.
        for field in ("input", "output", "tone"):
            if pilot.get(field) != review.get(field):
                errors.append(
                    f"Example {index}: {field} does not match."
                )

        if review.get("example_id") != index:
            errors.append(f"Example {index}: incorrect example_id.")

        if review.get("reviewed") is not True:
            errors.append(f"Example {index}: not marked reviewed.")

        if review.get("review_status") != "human_approved":
            errors.append(f"Example {index}: not human approved.")

        if pilot.get("tone") not in VALID_TONES:
            errors.append(f"Example {index}: invalid tone.")

        scores = review.get("scores", {})

        if set(scores) != REQUIRED_SCORE_KEYS:
            errors.append(
                f"Example {index}: incorrect score dimensions."
            )
            continue

        score_values = list(scores.values())

        if any(
            type(score) is not int or score not in (0, 1, 2)
            for score in score_values
        ):
            errors.append(f"Example {index}: invalid score value.")
            continue

        calculated_total = sum(score_values)

        if review.get("total_score") != calculated_total:
            errors.append(
                f"Example {index}: total score mismatch."
            )

        if review.get("maximum_score") != 10:
            errors.append(
                f"Example {index}: maximum score must be 10."
            )

        # Human-approved examples are retained regardless of score.
        if (
            review.get("reviewed") is True
            and review.get("review_status") == "human_approved"
        ):
            accepted = dict(pilot)
            accepted["review_metadata"] = {
                "review_status": "human_approved",
                "review_score": calculated_total,
                "review_maximum": 10,
                "review_notes": review.get("notes", ""),
            }
            accepted_records.append(accepted)

    # Verify summary totals.
    calculated_total = sum(
        review.get("total_score", 0)
        for review in reviews.values()
    )

    summary = review_data.get("summary", {})

    if summary.get("total_score") != calculated_total:
        errors.append("Summary total score does not match reviews.")

    if summary.get("maximum_score") != len(reviews) * 10:
        errors.append("Summary maximum score is incorrect.")

    print("\nValidation results")
    print("-" * 45)
    print(f"Accepted records: {len(accepted_records)}")
    print(f"Calculated score: {calculated_total}")
    print(f"Errors: {len(errors)}")

    if errors:
        for error in errors:
            print("[ERROR]", error)

        print("\nRESULT: VALIDATION FAILED")
        return

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        for record in accepted_records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    print("\nRESULT: VALIDATION PASSED")
    print(f"Accepted dataset saved to:\n{OUTPUT_FILE}")


if __name__ == "__main__":
    main()
