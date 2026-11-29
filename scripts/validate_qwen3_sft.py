
import json
from pathlib import Path
from collections import Counter


# ============================================================
# PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SFT_FILE = (
    ROOT / "dataset" / "processed"
    / "qwen3_sft_train.jsonl"
)

AUDIT_FILE = (
    ROOT / "dataset" / "processed"
    / "qwen3_sft_audit.jsonl"
)


# ============================================================
# EXPECTED CONFIGURATION
# ============================================================

EXPECTED_RECORDS = 72

EXPECTED_ROLES = [
    "system",
    "user",
    "assistant",
]

VALID_TONES = {
    "Professional",
    "Friendly",
    "Corporate",
    "Confident",
}

EXPECTED_SOURCES = {
    "seed": 12,
    "human_reviewed_pilot": 20,
    "human_approved_targeted": 40,
}

EXPECTED_TONES = {
    "Professional": 19,
    "Friendly": 18,
    "Corporate": 17,
    "Confident": 18,
}

EXPECTED_CATEGORIES = {
    "question_preservation": 8,
    "speaker_perspective_preservation": 8,
    "no_invented_facts_or_context": 8,
    "urgency_preservation": 8,
    "gratitude_preservation": 8,
}


# ============================================================
# JSONL LOADER
# ============================================================

def load_jsonl(path):

    if not path.exists():
        raise FileNotFoundError(
            f"File not found: {path}"
        )

    records = []

    with path.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():

                raise ValueError(
                    f"Blank line: {path.name}:{line_number}"
                )

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError as error:

                raise ValueError(
                    f"Invalid JSON: {path.name}:{line_number}: {error}"
                )

    return records


# ============================================================
# MAIN VALIDATION
# ============================================================

def main():

    errors = []

    print("\nTHOUGHTFILTER-1.0")
    print("QWEN3 SFT VALIDATION")
    print("=" * 55)

    # Load files
    sft = load_jsonl(SFT_FILE)
    audit = load_jsonl(AUDIT_FILE)

    # --------------------------------------------------------
    # Record count validation
    # --------------------------------------------------------

    if len(sft) != EXPECTED_RECORDS:

        errors.append(
            f"Expected {EXPECTED_RECORDS} conversations, "
            f"got {len(sft)}"
        )

    if len(audit) != EXPECTED_RECORDS:

        errors.append(
            f"Expected {EXPECTED_RECORDS} audit records, "
            f"got {len(audit)}"
        )

    if len(audit) != len(sft):

        errors.append(
            "SFT and audit record counts differ"
        )

    # --------------------------------------------------------
    # Counters
    # --------------------------------------------------------

    tone_counts = Counter()
    source_counts = Counter()
    category_counts = Counter()

    # --------------------------------------------------------
    # Validate each SFT conversation
    # --------------------------------------------------------

    for index, record in enumerate(sft, start=1):

        if not isinstance(record, dict):

            errors.append(
                f"Record {index}: conversation must be an object"
            )
            continue

        messages = record.get("messages")

        if not isinstance(messages, list):

            errors.append(
                f"Record {index}: messages must be a list"
            )
            continue

        if len(messages) != 3:

            errors.append(
                f"Record {index}: expected 3 messages, "
                f"got {len(messages)}"
            )
            continue

        # Validate message objects
        valid_messages = True

        for message in messages:

            if not isinstance(message, dict):

                errors.append(
                    f"Record {index}: message must be an object"
                )

                valid_messages = False
                continue

            content = message.get("content")

            if not isinstance(content, str):

                errors.append(
                    f"Record {index}: invalid message content"
                )

                valid_messages = False

            elif not content.strip():

                errors.append(
                    f"Record {index}: empty message content"
                )

                valid_messages = False

        if not valid_messages:
            continue

        # Validate roles
        roles = [
            message.get("role")
            for message in messages
        ]

        if roles != EXPECTED_ROLES:

            errors.append(
                f"Record {index}: incorrect message roles"
            )

        system_content = messages[0]["content"]
        user_content = messages[1]["content"]
        assistant_content = messages[2]["content"]

        # Validate system prompt
        if "ThoughtFilter" not in system_content:

            errors.append(
                f"Record {index}: system prompt missing"
            )

        if "Return only the rewritten message." not in system_content:

            errors.append(
                f"Record {index}: output rule missing"
            )

        # Validate user prompt
        if "Requested tone:" not in user_content:

            errors.append(
                f"Record {index}: requested tone missing"
            )

        if "Original message:" not in user_content:

            errors.append(
                f"Record {index}: original message missing"
            )

        # ----------------------------------------------------
        # Audit validation
        # ----------------------------------------------------

        if index > len(audit):
            continue

        audit_record = audit[index - 1]

        if not isinstance(audit_record, dict):

            errors.append(
                f"Audit record {index}: invalid object"
            )
            continue

        tone = audit_record.get("tone")

        source = audit_record.get("dataset_source")

        category = audit_record.get("category")

        if tone not in VALID_TONES:

            errors.append(
                f"Audit record {index}: invalid tone '{tone}'"
            )

        else:

            tone_counts[tone] += 1

        if source not in EXPECTED_SOURCES:

            errors.append(
                f"Audit record {index}: invalid source '{source}'"
            )

        else:

            source_counts[source] += 1

        # Verify targeted examples
        if source == "human_approved_targeted":

            if not category:

                errors.append(
                    f"Audit record {index}: targeted category missing"
                )

            else:

                category_counts[category] += 1

            if audit_record.get("review_status") != "human_approved":

                errors.append(
                    f"Audit record {index}: targeted example "
                    "is not human approved"
                )

        # Verify audit tone matches SFT user prompt
        if tone and f"Requested tone:\n{tone}" not in user_content:

            errors.append(
                f"Record {index}: audit tone does not match SFT prompt"
            )

    # --------------------------------------------------------
    # Distribution validation
    # --------------------------------------------------------

    if dict(source_counts) != EXPECTED_SOURCES:

        errors.append(
            f"Unexpected source distribution: {dict(source_counts)}"
        )

    if dict(tone_counts) != EXPECTED_TONES:

        errors.append(
            f"Unexpected tone distribution: {dict(tone_counts)}"
        )

    if dict(category_counts) != EXPECTED_CATEGORIES:

        errors.append(
            "Unexpected targeted category distribution: "
            f"{dict(category_counts)}"
        )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\nVALIDATION SUMMARY")
    print("-" * 55)

    print("SFT conversations:", len(sft))

    print("Audit records:", len(audit))

    print("Total messages:", len(sft) * 3)

    print("Tone distribution:", dict(tone_counts))

    print("Source distribution:", dict(source_counts))

    print("Targeted categories:", dict(category_counts))

    print("Errors:", len(errors))

    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    if errors:

        print("\nVALIDATION ERRORS")

        for error in errors:

            print("[ERROR]", error)

        print("\nRESULT: VALIDATION FAILED")

        return

    print("\nRESULT: VALIDATION PASSED")

    print(
        "Qwen3 conversational dataset is structurally valid."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
