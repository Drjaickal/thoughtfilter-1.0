
"""
ThoughtFilter-1.0
Consolidated Model Evaluation Report Generator

Combines:
1. Three-way generation comparison
2. Human evaluation scores
3. V2 automated quality audit
4. Experiment 02 training history

This report is evidence-based and does not claim
generalisation from the small held-out evaluation set.
"""

import json
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict


ROOT = Path(__file__).resolve().parents[1]
EVALUATION = ROOT / "evaluation"

COMPARISON_FILE = (
    EVALUATION / "thoughtfilter_three_way_comparison.json"
)

HUMAN_REVIEW_FILE = (
    EVALUATION / "three_way_human_review.json"
)

QUALITY_AUDIT_FILE = (
    EVALUATION / "three_way_quality_audit_v2.json"
)

TRAINING_HISTORY_FILE = (
    ROOT / "model" / "thoughtfilter-1.0"
    / "experiment-02" / "training_history.json"
)

OUTPUT_FILE = (
    EVALUATION / "THOUGHTFILTER_MODEL_EVALUATION_REPORT.md"
)


MODEL_NAMES = [
    "Base Qwen3-4B",
    "Experiment 01",
    "Experiment 02",
]


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def calculate_human_scores(review_data):

    reviews = review_data["reviews"]
    dimensions = review_data["dimensions"]

    summary = {}

    for model in MODEL_NAMES:

        total_score = 0
        maximum_score = 0
        reviewed_count = 0
        dimension_scores = defaultdict(int)

        for example_id, example_reviews in reviews.items():

            model_review = example_reviews.get(model)

            if not model_review:
                continue

            if not model_review.get("reviewed", False):
                continue

            reviewed_count += 1

            total_score += model_review["total_score"]
            maximum_score += model_review["maximum_score"]

            for dimension, score in model_review["scores"].items():
                dimension_scores[dimension] += score

        percentage = (
            total_score / maximum_score * 100
            if maximum_score else 0
        )

        summary[model] = {
            "reviewed_examples": reviewed_count,
            "total_score": total_score,
            "maximum_score": maximum_score,
            "percentage": percentage,
            "dimension_scores": dict(dimension_scores),
        }

    return summary, dimensions


def calculate_quality_summary(audit_data):

    summary = audit_data["model_summary"]

    results = {}

    for model in MODEL_NAMES:

        model_data = summary[model]

        results[model] = {
            "outputs": model_data["outputs"],
            "flagged_outputs": model_data["flagged_outputs"],
            "potential_issues": model_data["total_issues"],
            "informational_warnings": model_data["total_warnings"],
            "issue_breakdown": model_data["issue_counts"],
            "warning_breakdown": model_data["warning_counts"],
        }

    return results


def generate_report():

    comparison = load_json(COMPARISON_FILE)
    human_review = load_json(HUMAN_REVIEW_FILE)
    quality_audit = load_json(QUALITY_AUDIT_FILE)
    training_history = load_json(TRAINING_HISTORY_FILE)

    human_scores, dimensions = calculate_human_scores(
        human_review
    )

    quality_summary = calculate_quality_summary(
        quality_audit
    )

    example_count = comparison["evaluation_examples"]
    generation = comparison["generation"]

    latest_training = (
        training_history[-1]
        if training_history else {}
    )

    lines = []

    def add(text=""):
        lines.append(str(text))

    add("# ThoughtFilter-1.0 — Model Evaluation Report")
    add()
    add(
        f"**Generated:** "
        f"{datetime.now(timezone.utc).isoformat()}"
    )
    add()
    add("## 1. Project overview")
    add()
    add(
        "ThoughtFilter-1.0 is a communication refinement model "
        "fine-tuned from Qwen3-4B using QLoRA."
    )
    add()
    add(
        "The objective is to refine written communication while "
        "preserving meaning, speaker perspective, factual details, "
        "intent and requested tone."
    )
    add()
    add("## 2. Training configuration and recorded results")
    add()

    add("| Metric | Recorded value |")
    add("|---|---:|")

    training_metrics = [
        ("Base model", comparison["model"]),
        ("Training examples", latest_training.get("examples", "N/A")),
        (
            "Supervised tokens",
            latest_training.get("total_supervised_tokens", "N/A")
        ),
        (
            "Epochs recorded",
            latest_training.get("epoch", "N/A")
        ),
        (
            "Optimizer steps",
            latest_training.get("optimizer_steps", "N/A")
        ),
        (
            "Learning rate",
            latest_training.get("learning_rate", "N/A")
        ),
        (
            "Average example loss",
            latest_training.get("average_example_loss", "N/A")
        ),
        ("Fine-tuning method", "QLoRA"),
        ("Quantization", "4-bit NF4"),
        ("LoRA rank", 8),
        ("LoRA alpha", 16),
    ]

    for metric, value in training_metrics:
        add(f"| {metric} | {value} |")

    add()
    add(
        "Training loss is a training diagnostic and does not "
        "establish generalisation or output quality."
    )
    add()

    add("## 3. Held-out evaluation configuration")
    add()
    add(f"- Held-out examples: {example_count}")
    add(f"- Models compared: {len(MODEL_NAMES)}")
    add(
        f"- Maximum new tokens: "
        f"{generation.get('max_new_tokens', 'N/A')}"
    )
    add(
        f"- Sampling enabled: "
        f"{generation.get('do_sample', 'N/A')}"
    )
    add(
        "- Evaluation set: "
        f"{generation.get('evaluation_set', 'N/A')}"
    )
    add(
        "- The held-out examples were kept separate from "
        "the training dataset."
    )
    add()

    add("## 4. Human evaluation results")
    add()
    add(
        "Human review used seven dimensions, each scored "
        "from 0 to 2, giving a maximum of 14 points per example."
    )
    add()

    add(
        "| Model | Reviewed examples | Score | Maximum | Percentage |"
    )
    add("|---|---:|---:|---:|---:|")

    for model in MODEL_NAMES:

        result = human_scores[model]

        add(
            f"| {model} "
            f"| {result['reviewed_examples']} "
            f"| {result['total_score']} "
            f"| {result['maximum_score']} "
            f"| {result['percentage']:.2f}% |"
        )

    add()
    add("### Evaluation dimensions")
    add()

    for dimension in dimensions:
        add(f"- {dimension}")

    add()
    add("### Dimension-wise scores")
    add()

    add("| Dimension | Base | Experiment 01 | Experiment 02 |")
    add("|---|---:|---:|---:|")

    for dimension in dimensions:

        scores = []

        for model in MODEL_NAMES:
            scores.append(
                human_scores[model]["dimension_scores"].get(
                    dimension, 0
                )
            )

        add(
            f"| {dimension} "
            f"| {scores[0]} "
            f"| {scores[1]} "
            f"| {scores[2]} |"
        )

    add()
    add(
        "Human evaluation is a rubric-based assessment on a small "
        "held-out set. It is not an independent multi-rater benchmark."
    )
    add()

    add("## 5. Automated quality audit — V2")
    add()
    add(
        "The V2 evaluator performs rule-based diagnostic checks. "
        "It does not establish semantic correctness."
    )
    add()

    add(
        "| Model | Outputs | Flagged outputs | Potential issues | Warnings |"
    )
    add("|---|---:|---:|---:|---:|")

    for model in MODEL_NAMES:

        result = quality_summary[model]

        add(
            f"| {model} "
            f"| {result['outputs']} "
            f"| {result['flagged_outputs']} "
            f"| {result['potential_issues']} "
            f"| {result['informational_warnings']} |"
        )

    add()
    add("### Informational warning breakdown")
    add()

    for model in MODEL_NAMES:

        result = quality_summary[model]

        add(f"**{model}**")

        if result["warning_breakdown"]:

            for warning, count in sorted(
                result["warning_breakdown"].items()
            ):
                add(f"- {warning}: {count}")

        else:
            add("- No informational warnings.")

        add()

    add(
        "Potential issues and informational warnings must be "
        "interpreted in context. Absence of flags does not prove "
        "that an output is correct."
    )
    add()

    add("## 6. Notable qualitative observations")
    add()

    add("### Example 4 — commitment and limitation preservation")
    add()
    add(
        "All three models returned the original sentence unchanged:"
    )
    add()
    add(
        "> I can deliver the first part, but I cannot guarantee "
        "the remaining work by Friday."
    )
    add()
    add(
        "This preserves the delivery commitment, limitation and "
        "deadline. Identical output is not automatically a failure."
    )
    add()

    add("### Example 7 — gratitude and perspective preservation")
    add()
    add(
        "The Base Qwen3-4B output reversed the conversational "
        "perspective by responding as the recipient of gratitude."
    )
    add()
    add(
        "Experiment 01 and Experiment 02 preserved the original "
        "gratitude intent more closely according to the recorded "
        "human review."
    )
    add()

    add("## 7. Current model selection")
    add()
    add(
        "**Experiment 02 is the current candidate for further "
        "evaluation.**"
    )
    add()
    add(
        "Reasons:"
    )
    add()
    add(
        "- It achieved the highest recorded human-review score "
        "among the three evaluated models."
    )
    add(
        "- Its outputs received no potential-issue flags in "
        "the V2 rule-based audit."
    )
    add(
        "- Its recorded training run used 72 examples and "
        "completed 18 optimizer steps without the previously "
        "reported GPU out-of-memory issue."
    )
    add()
    add(
        "This selection is provisional. The current evaluation "
        "does not establish broad generalisation or production "
        "readiness."
    )
    add()

    add("## 8. Limitations")
    add()
    add(
        "- Only eight held-out examples were used for the "
        "three-way human evaluation."
    )
    add(
        "- Human scoring was performed by one reviewer using "
        "a structured rubric."
    )
    add(
        "- The seven dimensions were equally weighted."
    )
    add(
        "- Rule-based diagnostics can produce false positives "
        "and false negatives."
    )
    add(
        "- Lexical overlap does not establish semantic similarity."
    )
    add(
        "- One recorded training-history entry is available; "
        "a full loss curve cannot be inferred from it."
    )
    add(
        "- Larger, diverse and independently reviewed test sets "
        "are required before making broader quality claims."
    )
    add()

    add("## 9. Conclusion")
    add()
    add(
        "Experiment 02 is the strongest current candidate based "
        "on the recorded human-review results and the current "
        "automated diagnostic audit."
    )
    add()
    add(
        "Further evaluation should focus on meaning preservation, "
        "speaker perspective, factual consistency, question intent, "
        "urgency, gratitude and tone across a larger held-out dataset."
    )
    add()

    add("---")
    add()
    add(
        "**Report status:** Research and development evaluation. "
        "Not a production certification or independent benchmark."
    )

    OUTPUT_FILE.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("THOUGHTFILTER-1.0 REPORT GENERATED")
    print("=" * 65)

    print(f"\nOutput: {OUTPUT_FILE}")
    print(f"Human-reviewed examples: {example_count}")

    for model in MODEL_NAMES:
        result = human_scores[model]
        print(
            f"{model}: "
            f"{result['total_score']}/"
            f"{result['maximum_score']} "
            f"({result['percentage']:.2f}%)"
        )

    print("\nReport generation completed successfully.")


if __name__ == "__main__":
    generate_report()
