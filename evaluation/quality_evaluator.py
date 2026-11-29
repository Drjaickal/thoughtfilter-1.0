
import json
import re
from pathlib import Path
from collections import Counter


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "evaluation" / "baseline_results_v2.jsonl"
OUTPUT_FILE = ROOT / "evaluation" / "quality_report.json"

# Phrases that may indicate unsupported additions.
# These are warning patterns, not proof of hallucination.
RISK_PATTERNS = [
    r"\bI will ensure\b",
    r"\bwe will ensure\b",
    r"\bwe are currently\b",
    r"\bI have already\b",
    r"\bI believed it was necessary\b",
    r"\bplease let me know if you would like me to\b",
    r"\bI promise\b",
    r"\bI guarantee\b",
    r"\bI will take responsibility\b",
]

MIN_LENGTH = 8
MAX_LENGTH = 500


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize(text):
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text


# ============================================================
# QUALITY CHECKS
# ============================================================

def evaluate_example(example):

    original = example.get("input", "").strip()
    generated = example.get("generated_output", "").strip()

    warnings = []

    # Check generation status
    if example.get("status") != "success":
        warnings.append("GENERATION_FAILED")

    # Check empty response
    if not generated:
        warnings.append("EMPTY_OUTPUT")

    if generated:

        # Check unchanged response
        if normalize(original) == normalize(generated):
            warnings.append("UNCHANGED_OUTPUT")

        # Check suspicious response length
        if len(generated) < MIN_LENGTH:
            warnings.append("OUTPUT_TOO_SHORT")

        if len(generated) > MAX_LENGTH:
            warnings.append("OUTPUT_TOO_LONG")

        # Check possible unsupported additions
        for pattern in RISK_PATTERNS:
            if re.search(pattern, generated, re.IGNORECASE):
                warnings.append("POSSIBLE_UNSUPPORTED_ADDITION")
                break

    return {
        "tone": example.get("tone", "Unknown"),
        "input": original,
        "generated_output": generated,
        "warnings": warnings,
        "warning_count": len(warnings),
        "review_required": len(warnings) > 0,
    }


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Baseline results not found: {INPUT_FILE}"
        )

    examples = []

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                examples.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {error}"
                )

    if not examples:
        raise ValueError("No evaluation examples found.")

    reports = [
        evaluate_example(example)
        for example in examples
    ]

    # Summary statistics
    warning_counts = Counter()

    for report in reports:
        warning_counts.update(report["warnings"])

    flagged = sum(
        report["review_required"]
        for report in reports
    )

    clean = len(reports) - flagged

    summary = {
        "model": "qwen2.5:3b",
        "evaluation_file": INPUT_FILE.name,
        "total_examples": len(reports),
        "flagged_for_review": flagged,
        "no_heuristic_warnings": clean,
        "warning_counts": dict(warning_counts),
        "note": (
            "Heuristic warnings are not definitive quality "
            "or hallucination judgments. Human review is required."
        ),
        "results": reports,
    }

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Terminal report
    print("\n" + "=" * 55)
    print("THOUGHT FILTER — QUALITY EVALUATION")
    print("=" * 55)

    print(f"Total examples: {len(reports)}")
    print(f"Flagged for review: {flagged}")
    print(f"No heuristic warnings: {clean}")

    print("\nWarning breakdown:")

    if warning_counts:
        for warning, count in warning_counts.items():
            print(f"- {warning}: {count}")
    else:
        print("No heuristic warnings detected.")

    print("\nIndividual results:")

    for index, report in enumerate(reports, start=1):

        status = (
            "REVIEW REQUIRED"
            if report["review_required"]
            else "NO FLAGS"
        )

        print(f"\n[{index}] {report['tone']} — {status}")

        if report["warnings"]:
            for warning in report["warnings"]:
                print(f"  - {warning}")

        else:
            print("  - No heuristic warnings")

    print("\n" + "=" * 55)
    print(f"Report saved: {OUTPUT_FILE}")
    print("=" * 55)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
