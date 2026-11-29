
import json
from pathlib import Path
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "evaluation" / "human_review.json"
OUTPUT_FILE = ROOT / "evaluation" / "THOUGHTFILTER_BASELINE_REPORT.md"


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    data = json.loads(INPUT_FILE.read_text(encoding="utf-8"))
    reviews = data["reviews"]

    if not reviews:
        raise ValueError("No human reviews found.")

    dimensions = data["dimensions"]

    total_score = sum(
        review["total_score"] for review in reviews.values()
    )

    maximum_score = sum(
        review["maximum_score"] for review in reviews.values()
    )

    average = total_score / len(reviews)
    percentage = (total_score / maximum_score) * 100

    lines = [
        "# ThoughtFilter-1.0",
        "",
        "## Baseline Human Evaluation Report",
        "",
        f"Model: {data.get('model', 'Unknown')}",
        f"Evaluation date: {datetime.now(timezone.utc).strftime('%Y-%m-%d')}",
        "",
        "## Overall results",
        "",
        f"- Reviewed examples: {len(reviews)}",
        f"- Total score: {total_score}/{maximum_score}",
        f"- Average score: {average:.2f}/10",
        f"- Overall percentage: {percentage:.2f}%",
        "",
        "## Dimension-wise performance",
        "",
        "| Dimension | Score | Maximum | Average |",
        "|---|---:|---:|---:|",
    ]

    for dimension in dimensions:

        score = sum(
            review["scores"][dimension]
            for review in reviews.values()
        )

        maximum = len(reviews) * 2

        lines.append(
            f"| {dimension} | {score} | {maximum} | "
            f"{score / len(reviews):.2f}/2 |"
        )

    lines.extend([
        "",
        "## Individual results",
        "",
        "| Example | Tone | Score |",
        "|---|---|---:|",
    ])

    for example_id, review in sorted(
        reviews.items(),
        key=lambda item: int(item[0])
    ):

        lines.append(
            f"| {example_id} | {review['tone']} | "
            f"{review['total_score']}/10 |"
        )

    lines.extend([
        "",
        "## Reviewer observations",
        "",
    ])

    for example_id, review in sorted(
        reviews.items(),
        key=lambda item: int(item[0])
    ):

        lines.extend([
            f"### Example {example_id} - {review['tone']}",
            "",
            f"**Score:** {review['total_score']}/10",
            "",
            f"**Original:** {review['input']}",
            "",
            f"**Generated:** {review['generated_output']}",
            "",
            f"**Reviewer notes:** {review['notes'] or 'No notes provided.'}",
            "",
        ])

    lines.extend([
        "## Limitations",
        "",
        "- Evaluation uses eight examples only.",
        "- Scores represent one human reviewer's judgement.",
        "- Results do not establish general model performance.",
        "- Larger, independently reviewed test sets are needed.",
        "",
        "## Conclusion",
        "",
        f"The baseline model achieved {average:.2f}/10 "
        f"across {len(reviews)} reviewed examples.",
        "",
        "This report establishes the initial reference point "
        "for future ThoughtFilter model improvements.",
    ])

    OUTPUT_FILE.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("=" * 50)
    print("THOUGHTFILTER BASELINE REPORT")
    print("=" * 50)
    print(f"Reviewed examples: {len(reviews)}")
    print(f"Average score: {average:.2f}/10")
    print(f"Overall percentage: {percentage:.2f}%")
    print(f"Report saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
