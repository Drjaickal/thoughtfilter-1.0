
"""
ThoughtFilter-1.0
Three-Way Automated Quality Audit — V2

Audits Base Qwen3-4B, Experiment 01 and Experiment 02
using the same held-out evaluation examples.

This is a rule-based diagnostic tool, NOT a semantic evaluator.

V2 improvements:
- Better question-intent detection.
- More conservative negative-force diagnostics.
- Separates potential issues from informational warnings.
- Treats identical outputs as informational, not automatic failures.
- Generates separate V2 JSON and Markdown reports.
"""

import json
import re
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "evaluation" /
    "thoughtfilter_three_way_comparison.json"
)

OUTPUT_FILE = (
    ROOT / "evaluation" /
    "three_way_quality_audit_v2.json"
)

REPORT_FILE = (
    ROOT / "evaluation" /
    "THREE_WAY_QUALITY_AUDIT_V2.md"
)


MODEL_FIELDS = {
    "Base Qwen3-4B": "base_qwen3_output",
    "Experiment 01": "experiment_01_output",
    "Experiment 02": "experiment_02_output",
}


PERSPECTIVE_WORDS = {
    "i", "me", "my", "mine",
    "we", "us", "our", "ours",
    "you", "your", "yours",
    "he", "she", "they", "them",
    "their", "it"
}


# Strong negative or refusal signals.
NEGATIVE_FORCE_PATTERNS = [
    r"\bnever\b",
    r"\bcannot\b",
    r"\bcan't\b",
    r"\bwon't\b",
    r"\brefuse\b",
    r"\bdecline\b",
    r"\bdo not agree\b",
    r"\bdon't agree\b",
    r"\bnot agree\b",
    r"\bnot comfortable\b",
    r"\bnot in a position\b",
    r"\bunable to\b",
    r"\bwithout\b",
    r"\bneither\b",
    r"\bno agreement\b",
]


# These expressions can preserve negative meaning
# even when the original wording changes.
NEGATIVE_EQUIVALENT_PATTERNS = [
    r"\bnot\b",
    r"\bno\b",
    r"\bnever\b",
    r"\bcannot\b",
    r"\bcan't\b",
    r"\bwon't\b",
    r"\brefuse\b",
    r"\bdecline\b",
    r"\bdisagree\b",
    r"\bunable\b",
    r"\bwithout\b",
    r"\bneither\b",
    r"\bnot comfortable\b",
    r"\bnot in a position\b",
]


POSITIVE_COMMITMENT_PATTERNS = [
    r"\bi agree\b",
    r"\bwe agree\b",
    r"\bi will\b",
    r"\bwe will\b",
    r"\bi can\b",
    r"\bwe can\b",
    r"\bi accept\b",
    r"\bwe accept\b",
    r"\bi confirm\b",
    r"\bwe confirm\b",
]


URGENCY_PATTERNS = [
    r"\bright now\b",
    r"\bimmediately\b",
    r"\bas soon as possible\b",
    r"\bat the earliest\b",
    r"\btoday\b",
    r"\btonight\b",
    r"\bdeadline\b",
    r"\bby\s+\w+\b",
    r"\ball day\b",
]


GRATITUDE_PATTERNS = [
    r"\bthank",
    r"\bappreciat",
    r"\bgrateful\b",
    r"\bthanks\b",
]


COMMITMENT_PATTERNS = [
    r"\bcommit",
    r"\bguarantee",
    r"\bpromise",
    r"\bagree",
    r"\bdeliver",
    r"\bwill\b",
    r"\bwon't\b",
]


# Detect actual questions rather than question-related words
# appearing anywhere in a sentence.
QUESTION_OPENERS = [
    r"^\s*(why|what|when|where|who|whom|whose|which|how)\b",
    r"^\s*(can|could|would|will|should|do|does|did|is|are|am|was|were|have|has|had)\b",
]


TONE_MARKERS = {
    "Professional": [
        "please",
        "would appreciate",
        "could you",
        "thank you",
        "kindly",
    ],
    "Corporate": [
        "please",
        "appreciate",
        "assistance",
        "resolution",
        "regarding",
    ],
    "Friendly": [
        "hey",
        "hi",
        "thanks",
        "thank you",
        "sorry",
        "appreciate",
    ],
    "Confident": [
        "will",
        "can",
        "commit",
        "agree",
        "guarantee",
        "however",
    ],
}


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required input file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def tokenize(text):
    return re.findall(r"\b[\w']+\b", text.lower())


def matches_any(text, patterns):
    return any(
        re.search(pattern, text, flags=re.IGNORECASE)
        for pattern in patterns
    )


def has_negative_force(text):
    return matches_any(text, NEGATIVE_FORCE_PATTERNS)


def has_negative_equivalent(text):
    return matches_any(
        text,
        NEGATIVE_EQUIVALENT_PATTERNS
    )


def is_actual_question(text):
    """
    Detect an actual question using punctuation or
    an interrogative opening structure.

    Words such as 'why' appearing later in a sentence
    do not automatically make it a question.
    """

    cleaned = text.strip()

    if not cleaned:
        return False

    if "?" in cleaned:
        return True

    return matches_any(cleaned, QUESTION_OPENERS)


def find_missing_signal(source, output, patterns):
    source_has_signal = matches_any(source, patterns)
    output_has_signal = matches_any(output, patterns)

    return source_has_signal and not output_has_signal


def audit_output(example, model_name, output):

    source = example.get("input", "")
    expected = example.get("expected_output", "")
    tone = example.get("tone", "Unknown")

    output = (
        output.strip()
        if isinstance(output, str)
        else ""
    )

    source_tokens = tokenize(source)
    output_tokens = tokenize(output)

    source_words = len(source_tokens)
    output_words = len(output_tokens)

    source_word_set = set(source_tokens)
    output_word_set = set(output_tokens)

    potential_issues = []
    informational_warnings = []

    checks = {}

    # 1. Basic output validation

    checks["non_empty"] = bool(output)

    if not output:
        potential_issues.append("EMPTY_OUTPUT")

    # 2. Output length

    if source_words > 0:
        length_ratio = output_words / source_words
    else:
        length_ratio = 0.0

    checks["source_word_count"] = source_words
    checks["output_word_count"] = output_words
    checks["output_to_input_length_ratio"] = round(
        length_ratio, 3
    )

    if output and length_ratio < 0.35:
        potential_issues.append("POSSIBLY_TOO_SHORT")

    if output and length_ratio > 3.0:
        informational_warnings.append(
            "OUTPUT_MUCH_LONGER_THAN_INPUT"
        )

    # 3. Identical output

    identical = (
        output.lower().strip() == source.lower().strip()
        if output else False
    )

    checks["identical_to_input"] = identical

    if identical:
        informational_warnings.append(
            "OUTPUT_IDENTICAL_TO_INPUT"
        )

    # 4. Lexical overlap

    if source_word_set:
        overlap = source_word_set.intersection(
            output_word_set
        )
        overlap_ratio = len(overlap) / len(source_word_set)
    else:
        overlap_ratio = 0.0

    checks["source_lexical_overlap"] = round(
        overlap_ratio, 3
    )

    if output and overlap_ratio < 0.20:
        informational_warnings.append(
            "LOW_LEXICAL_OVERLAP_REVIEW_MEANING"
        )

    # 5. Perspective signals

    source_perspective = source_word_set.intersection(
        PERSPECTIVE_WORDS
    )

    output_perspective = output_word_set.intersection(
        PERSPECTIVE_WORDS
    )

    checks["source_perspective_signals"] = sorted(
        source_perspective
    )

    checks["output_perspective_signals"] = sorted(
        output_perspective
    )

    if source_perspective and not output_perspective:
        potential_issues.append(
            "POSSIBLE_PERSPECTIVE_CHANGE"
        )

    # 6. Negative-force diagnostic

    source_negative = has_negative_force(source)
    output_negative = has_negative_equivalent(output)

    positive_commitment = matches_any(
        output,
        POSITIVE_COMMITMENT_PATTERNS
    )

    possible_negative_softening = (
        source_negative
        and not output_negative
        and positive_commitment
    )

    checks["source_has_negative_force"] = source_negative
    checks["output_has_negative_equivalent"] = output_negative
    checks["output_has_positive_commitment"] = (
        positive_commitment
    )

    checks["possible_negative_force_softening"] = (
        possible_negative_softening
    )

    if possible_negative_softening:
        potential_issues.append(
            "POSSIBLE_NEGATIVE_FORCE_SOFTENING"
        )

    # 7. Urgency preservation

    urgency_loss = find_missing_signal(
        source,
        output,
        URGENCY_PATTERNS
    )

    checks["possible_urgency_loss"] = urgency_loss

    if urgency_loss:
        informational_warnings.append(
            "POSSIBLE_URGENCY_LOSS_REVIEW"
        )

    # 8. Gratitude preservation

    gratitude_loss = find_missing_signal(
        source,
        output,
        GRATITUDE_PATTERNS
    )

    checks["possible_gratitude_loss"] = gratitude_loss

    if gratitude_loss:
        informational_warnings.append(
            "POSSIBLE_GRATITUDE_LOSS_REVIEW"
        )

    # 9. Commitment preservation

    commitment_change = find_missing_signal(
        source,
        output,
        COMMITMENT_PATTERNS
    )

    checks["possible_commitment_change"] = (
        commitment_change
    )

    if commitment_change:
        informational_warnings.append(
            "POSSIBLE_COMMITMENT_CHANGE_REVIEW"
        )

    # 10. Actual question-intent preservation

    source_question = is_actual_question(source)
    output_question = is_actual_question(output)

    checks["source_is_actual_question"] = source_question
    checks["output_is_actual_question"] = output_question

    if source_question and not output_question:
        potential_issues.append(
            "POSSIBLE_QUESTION_INTENT_CHANGE"
        )

    # 11. Tone indicators

    tone_markers = TONE_MARKERS.get(tone, [])

    found_markers = [
        marker
        for marker in tone_markers
        if marker in output.lower()
    ]

    checks["tone"] = tone
    checks["tone_markers_found"] = found_markers

    # 12. Reference similarity

    expected_tokens = set(tokenize(expected))

    if expected_tokens:
        reference_overlap = (
            len(expected_tokens.intersection(output_word_set))
            / len(expected_tokens)
        )
    else:
        reference_overlap = 0.0

    checks["reference_lexical_overlap"] = round(
        reference_overlap, 3
    )

    checks["reference_overlap_warning"] = (
        "Lexical similarity is not semantic correctness."
    )

    return {
        "example": example.get("example"),
        "tone": tone,
        "context": example.get("context"),
        "model": model_name,
        "input": source,
        "output": output,
        "diagnostics": checks,
        "potential_issues": potential_issues,
        "informational_warnings": informational_warnings,
        "issue_count": len(potential_issues),
        "warning_count": len(informational_warnings),
        "requires_human_review": bool(
            potential_issues or informational_warnings
        ),
    }


def build_report(
    audit_results,
    model_summary,
    total_examples
):

    lines = [
        "# ThoughtFilter-1.0 — Three-Way Quality Audit V2",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Evaluation configuration",
        "",
        f"- Held-out examples: {total_examples}",
        f"- Models evaluated: {len(MODEL_FIELDS)}",
        "- Evaluation type: Rule-based diagnostic audit",
        "- This report does not establish semantic correctness.",
        "",
        "## Model summary",
        "",
        "| Model | Outputs | Potentially flagged | Potential issues | Informational warnings |",
        "|---|---:|---:|---:|---:|",
    ]

    for model_name in MODEL_FIELDS:

        summary = model_summary[model_name]

        lines.append(
            f"| {model_name} "
            f"| {summary['outputs']} "
            f"| {summary['flagged_outputs']} "
            f"| {summary['total_issues']} "
            f"| {summary['total_warnings']} |"
        )

    lines.extend([
        "",
        "## Potential issue breakdown",
        "",
    ])

    for model_name in MODEL_FIELDS:

        summary = model_summary[model_name]

        lines.append(f"### {model_name}")
        lines.append("")

        if summary["issue_counts"]:
            for issue, count in sorted(
                summary["issue_counts"].items()
            ):
                lines.append(f"- {issue}: {count}")
        else:
            lines.append("- No potential issues detected.")

        lines.append("")

    lines.extend([
        "## Outputs requiring human inspection",
        "",
    ])

    flagged = [
        result
        for result in audit_results
        if result["requires_human_review"]
    ]

    if not flagged:
        lines.append(
            "No outputs were flagged by the configured rules."
        )

    else:

        for result in flagged:

            lines.extend([
                f"### Example {result['example']} — {result['model']}",
                "",
                f"**Tone:** {result['tone']}",
                "",
                f"**Input:** {result['input']}",
                "",
                f"**Output:** {result['output']}",
                "",
            ])

            if result["potential_issues"]:
                lines.append("**Potential issues:**")
                lines.append("")

                for issue in result["potential_issues"]:
                    lines.append(f"- {issue}")

                lines.append("")

            if result["informational_warnings"]:
                lines.append("**Informational warnings:**")
                lines.append("")

                for warning in result["informational_warnings"]:
                    lines.append(f"- {warning}")

                lines.append("")

    lines.extend([
        "## Limitations",
        "",
        "- This is a rule-based diagnostic, not a semantic evaluator.",
        "- Keyword rules can produce false positives and false negatives.",
        "- Lexical overlap cannot prove meaning preservation.",
        "- Perspective signals do not reliably establish speaker identity.",
        "- Tone markers do not establish whether a tone is appropriate.",
        "- Identical output is informational, not automatically a failure.",
        "- Human review remains necessary.",
        "",
    ])

    return "\n".join(lines)


def main():

    data = load_json(INPUT_FILE)

    examples = data.get("results", [])

    if not examples:
        raise ValueError(
            "No evaluation results found in input JSON."
        )

    audit_results = []

    model_summary = {
        model: {
            "outputs": 0,
            "flagged_outputs": 0,
            "total_issues": 0,
            "total_warnings": 0,
            "issue_counts": defaultdict(int),
            "warning_counts": defaultdict(int),
        }
        for model in MODEL_FIELDS
    }

    # Audit all examples for all three models.

    for example in examples:

        for model_name, field in MODEL_FIELDS.items():

            output = example.get(field, "")

            result = audit_output(
                example=example,
                model_name=model_name,
                output=output,
            )

            audit_results.append(result)

            summary = model_summary[model_name]

            summary["outputs"] += 1

            if result["requires_human_review"]:
                summary["flagged_outputs"] += 1

            summary["total_issues"] += result["issue_count"]

            summary["total_warnings"] += (
                result["warning_count"]
            )

            for issue in result["potential_issues"]:
                summary["issue_counts"][issue] += 1

            for warning in result["informational_warnings"]:
                summary["warning_counts"][warning] += 1

    # Convert defaultdicts into ordinary dictionaries.

    for summary in model_summary.values():

        summary["issue_counts"] = dict(
            summary["issue_counts"]
        )

        summary["warning_counts"] = dict(
            summary["warning_counts"]
        )

    # Construct machine-readable report.

    report = {
        "project": "ThoughtFilter-1.0",
        "audit_version": "V2",
        "audit_type": "Rule-based diagnostic audit",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_file": str(INPUT_FILE),
        "evaluation_examples": len(examples),
        "models": list(MODEL_FIELDS.keys()),
        "total_outputs_audited": len(audit_results),
        "model_summary": model_summary,
        "results": audit_results,
        "limitations": [
            "Rule-based flags do not prove semantic errors.",
            "Lexical overlap is not semantic similarity.",
            "Human review remains necessary.",
        ],
    }

    OUTPUT_FILE.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8",
    )

    markdown_report = build_report(
        audit_results,
        model_summary,
        len(examples),
    )

    REPORT_FILE.write_text(
        markdown_report,
        encoding="utf-8",
    )

    # Console summary.

    print("\n" + "=" * 65)
    print("THOUGHTFILTER-1.0 — QUALITY AUDIT V2 COMPLETED")
    print("=" * 65)

    print(f"\nEvaluation examples: {len(examples)}")
    print(f"Models evaluated: {len(MODEL_FIELDS)}")
    print(f"Total outputs audited: {len(audit_results)}")

    print("\nMODEL SUMMARY")

    for model_name, summary in model_summary.items():

        print(f"\n{model_name}")
        print(f"  Outputs: {summary['outputs']}")
        print(
            f"  Potentially flagged outputs: "
            f"{summary['flagged_outputs']}"
        )
        print(
            f"  Potential issues: "
            f"{summary['total_issues']}"
        )
        print(
            f"  Informational warnings: "
            f"{summary['total_warnings']}"
        )

    print("\nFILES GENERATED")
    print(f"JSON: {OUTPUT_FILE}")
    print(f"Markdown: {REPORT_FILE}")

    print("\nIMPORTANT:")
    print("Potential issues require human interpretation.")
    print("Informational warnings are not automatic failures.")
    print("This audit does not measure semantic correctness.")


if __name__ == "__main__":
    main()
