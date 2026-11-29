
import json
from pathlib import Path
from collections import Counter


# ============================================================
# PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "dataset" / "processed"
    / "thought_filter_train_v3.jsonl"
)

OUTPUT_FILE = (
    ROOT / "dataset" / "processed"
    / "qwen3_sft_train.jsonl"
)

AUDIT_FILE = (
    ROOT / "dataset" / "processed"
    / "qwen3_sft_audit.jsonl"
)


# ============================================================
# EXPECTED DATASET CONFIGURATION
# ============================================================

EXPECTED_RECORDS = 72

EXPECTED_SOURCES = {
    "seed": 12,
    "human_reviewed_pilot": 20,
    "human_approved_targeted": 40,
}

EXPECTED_TARGETED_CATEGORIES = {
    "question_preservation": 8,
    "speaker_perspective_preservation": 8,
    "no_invented_facts_or_context": 8,
    "urgency_preservation": 8,
    "gratitude_preservation": 8,
}


# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are ThoughtFilter, an AI communication rewriting assistant.

Your task is to rewrite the user's message in the requested tone.

Rules:
1. Preserve the original meaning and intent.
2. Preserve the speaker's perspective and point of view.
3. Never invent facts, dates, deadlines, promises or commitments.
4. Do not remove important information or conditions.
5. Do not change a question into a statement or vice versa.
6. Follow the requested tone without changing the underlying meaning.
7. Return only the rewritten message.
8. Do not explain your changes.
""".strip()


# ============================================================
# JSONL UTILITIES
# ============================================================

def read_jsonl(path):
    records = []

    with path.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {error}"
                )

            records.append(record)

    return records


def write_jsonl(path, records):

    with path.open("w", encoding="utf-8") as file:

        for record in records:

            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


# ============================================================
# USER PROMPT BUILDER
# Supports original and targeted dataset formats
# ============================================================

def build_user_prompt(record):

    instruction = record.get(
        "instruction",
        "Rewrite the original message in the requested tone."
    )

    original_message = record["input"].strip()

    tone = record["tone"].strip()

    parts = [
        f"Instruction:\n{instruction.strip()}",
        f"Requested tone:\n{tone}",
    ]

    context = record.get("context", "")

    if context.strip():

        parts.append(
            f"Context:\n{context.strip()}"
        )

    parts.append(
        f"Original message:\n{original_message}"
    )

    return "\n\n".join(parts)


# ============================================================
# DATASET VALIDATION
# ============================================================

def validate_records(records):

    if len(records) != EXPECTED_RECORDS:

        raise ValueError(
            f"Expected {EXPECTED_RECORDS} records, "
            f"found {len(records)}"
        )

    required_fields = [
        "input",
        "tone",
        "output",
        "dataset_source",
    ]

    source_counts = Counter()
    tone_counts = Counter()
    targeted_category_counts = Counter()

    seen = set()

    for index, record in enumerate(records, start=1):

        if not isinstance(record, dict):

            raise ValueError(
                f"Record {index} is not a JSON object"
            )

        # Validate required fields
        for field in required_fields:

            if field not in record:

                raise ValueError(
                    f"Record {index}: Missing field '{field}'"
                )

        # Validate required text fields
        for field in ["input", "tone", "output"]:

            if (
                not isinstance(record[field], str)
                or not record[field].strip()
            ):

                raise ValueError(
                    f"Record {index}: Empty or invalid '{field}'"
                )

        # Validate optional instruction
        if "instruction" in record:

            if not isinstance(record["instruction"], str):

                raise ValueError(
                    f"Record {index}: Instruction must be a string"
                )

        # Validate optional context
        context = record.get("context", "")

        if not isinstance(context, str):

            raise ValueError(
                f"Record {index}: Context must be a string"
            )

        # Count source and tone
        source = record["dataset_source"]

        source_counts[source] += 1

        tone_counts[record["tone"]] += 1

        # Duplicate detection
        key = (
            record["input"].strip().lower(),
            record["tone"].strip().lower(),
        )

        if key in seen:

            raise ValueError(
                f"Duplicate input/tone combination "
                f"at record {index}"
            )

        seen.add(key)

        # Targeted example validation
        if source == "human_approved_targeted":

            category = record.get("category")

            if not category:

                raise ValueError(
                    f"Record {index}: Targeted example "
                    "has no category"
                )

            if record.get("review_status") != "human_approved":

                raise ValueError(
                    f"Record {index}: Targeted example "
                    "is not human approved"
                )

            targeted_category_counts[category] += 1

    # Verify source distribution
    if dict(source_counts) != EXPECTED_SOURCES:

        raise ValueError(
            "Unexpected source distribution: "
            f"{dict(source_counts)}"
        )

    # Verify targeted category distribution
    if dict(targeted_category_counts) != EXPECTED_TARGETED_CATEGORIES:

        raise ValueError(
            "Unexpected targeted category distribution: "
            f"{dict(targeted_category_counts)}"
        )

    return (
        source_counts,
        tone_counts,
        targeted_category_counts,
    )


# ============================================================
# SFT DATASET GENERATION
# ============================================================

def main():

    print("\nTHOUGHTFILTER-1.0")

    print("QWEN3-4B SFT DATA PREPARATION")

    print("=" * 55)

    # Check input file
    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Training input not found: {INPUT_FILE}"
        )

    # Load dataset
    records = read_jsonl(INPUT_FILE)

    print("Input records:", len(records))

    # Validate complete dataset
    (
        source_counts,
        tone_counts,
        category_counts,
    ) = validate_records(records)

    print("\nINPUT VALIDATION SUCCESSFUL")

    # Prepare output collections
    sft_records = []

    audit_records = []

    # Generate conversations
    for index, record in enumerate(records, start=1):

        user_prompt = build_user_prompt(record)

        conversation = {

            "messages": [

                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },

                {
                    "role": "user",
                    "content": user_prompt,
                },

                {
                    "role": "assistant",
                    "content": record["output"].strip(),
                },

            ]

        }

        sft_records.append(conversation)

        # Preserve audit metadata
        audit_records.append({

            "example_id": index,

            "original_id": record.get("id"),

            "tone": record["tone"],

            "category": record.get("category"),

            "difficulty": record.get("difficulty"),

            "dataset_source": record.get("dataset_source"),

            "review_status": record.get("review_status"),

            "review_metadata": record.get("review_metadata"),

            "review_method": record.get("review_method"),

            "review_notes": record.get("review_notes"),

        })

    # Create output directory
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save SFT dataset
    write_jsonl(
        OUTPUT_FILE,
        sft_records,
    )

    # Save audit metadata
    write_jsonl(
        AUDIT_FILE,
        audit_records,
    )

    # ========================================================
    # OUTPUT VERIFICATION
    # ========================================================

    saved_sft = read_jsonl(OUTPUT_FILE)

    saved_audit = read_jsonl(AUDIT_FILE)

    if len(saved_sft) != EXPECTED_RECORDS:

        raise ValueError(
            "Saved SFT record count verification failed"
        )

    if len(saved_audit) != EXPECTED_RECORDS:

        raise ValueError(
            "Saved audit record count verification failed"
        )

    # Verify every conversation
    for index, conversation in enumerate(saved_sft, start=1):

        messages = conversation.get("messages", [])

        if len(messages) != 3:

            raise ValueError(
                f"Conversation {index} does not "
                "contain exactly 3 messages"
            )

        expected_roles = [
            "system",
            "user",
            "assistant",
        ]

        actual_roles = [
            message.get("role")
            for message in messages
        ]

        if actual_roles != expected_roles:

            raise ValueError(
                f"Conversation {index}: Invalid message roles"
            )

        for message in messages:

            if not isinstance(message.get("content"), str):

                raise ValueError(
                    f"Conversation {index}: "
                    "Invalid message content"
                )

            if not message["content"].strip():

                raise ValueError(
                    f"Conversation {index}: Empty message content"
                )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\nSFT PREPARATION SUMMARY")

    print("-" * 55)

    print("Total conversations:", len(saved_sft))

    print("Total messages:", len(saved_sft) * 3)

    print("Messages per conversation: 3")

    print("Source distribution:", dict(source_counts))

    print("Tone distribution:", dict(tone_counts))

    print(
        "Targeted category distribution:",
        dict(category_counts)
    )

    print("Duplicate input/tone pairs: 0")

    print("Evaluation examples included: 0")

    print("Saved SFT records verified:", len(saved_sft))

    print("Saved audit records verified:", len(saved_audit))

    print("\nSFT dataset:", OUTPUT_FILE)

    print("Audit metadata:", AUDIT_FILE)

    print("\nRESULT: SFT PREPARATION SUCCESSFUL")

    # Preview
    print("\nFIRST CONVERSATION PREVIEW")

    print("-" * 55)

    print(
        json.dumps(
            saved_sft[0],
            ensure_ascii=False,
            indent=2,
        )
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
