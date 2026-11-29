
import json
from pathlib import Path

import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "evaluation" / "baseline_results_v2.jsonl"
OUTPUT_FILE = ROOT / "evaluation" / "human_review.json"

DIMENSIONS = [
    "Meaning preservation",
    "Perspective preservation",
    "Factual consistency",
    "Tone accuracy",
    "Commitment preservation",
]


# ============================================================
# DATA MANAGEMENT
# ============================================================

def load_examples():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Baseline file not found: {INPUT_FILE}"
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

    return examples


def load_reviews():

    if not OUTPUT_FILE.exists():
        return {}

    try:
        data = json.loads(OUTPUT_FILE.read_text(encoding="utf-8"))
        return data.get("reviews", {})
    except (json.JSONDecodeError, AttributeError):
        st.error("Existing review file is invalid. Back it up before replacing it.")
        st.stop()


def save_reviews(reviews):

    data = {
        "project": "ThoughtFilter-1.0",
        "model": "qwen2.5:3b",
        "scoring_scale": {
            "0": "Failed",
            "1": "Partially preserved",
            "2": "Fully preserved",
        },
        "dimensions": DIMENSIONS,
        "reviews": reviews,
    }

    OUTPUT_FILE.write_text(
        json.dumps(data, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ThoughtFilter Human Evaluation",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 ThoughtFilter-1.0")
st.subheader("Human Evaluation Dashboard")

st.caption(
    "Review model-generated messages for meaning, perspective, "
    "facts, tone and commitments."
)


# ============================================================
# LOAD DATA
# ============================================================

try:
    examples = load_examples()
    reviews = load_reviews()

except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()


# ============================================================
# SESSION STATE
# ============================================================

if "current_index" not in st.session_state:
    st.session_state.current_index = 0

if "reviews" not in st.session_state:
    st.session_state.reviews = reviews

index = st.session_state.current_index
total = len(examples)

# Keep index within valid range
index = max(0, min(index, total - 1))
st.session_state.current_index = index

example = examples[index]
example_id = str(index + 1)

existing = st.session_state.reviews.get(example_id, {})


# ============================================================
# PROGRESS
# ============================================================

completed = len(st.session_state.reviews)

st.progress(
    completed / total,
    text=f"Reviewed {completed} of {total} examples",
)

col1, col2, col3 = st.columns(3)

col1.metric("Total examples", total)
col2.metric("Reviewed", completed)
col3.metric("Remaining", total - completed)

st.divider()


# ============================================================
# NAVIGATION
# ============================================================

nav1, nav2, nav3 = st.columns([1, 2, 1])

with nav1:
    if st.button(
        "← Previous",
        disabled=index == 0,
        use_container_width=True,
    ):
        st.session_state.current_index -= 1
        st.rerun()

with nav2:
    st.markdown(
        f"<h3 style='text-align:center'>Example {index + 1} / {total}</h3>",
        unsafe_allow_html=True,
    )

with nav3:
    if st.button(
        "Next →",
        disabled=index == total - 1,
        use_container_width=True,
    ):
        st.session_state.current_index += 1
        st.rerun()


# ============================================================
# ORIGINAL AND GENERATED MESSAGES
# ============================================================

st.markdown("### Example details")

st.write(f"**Requested tone:** {example.get('tone', 'Unknown')}")

st.write("**Original message**")

st.info(example.get("input", ""))

st.write("**Model-generated response**")

st.success(example.get("generated_output", ""))

st.divider()


# ============================================================
# HUMAN SCORING
# ============================================================

st.markdown("### Human quality assessment")

st.caption(
    "0 = Failed | 1 = Partially preserved | 2 = Fully preserved"
)

with st.form(key=f"review_form_{example_id}"):

    scores = {}

    for dimension in DIMENSIONS:

        scores[dimension] = st.radio(
            dimension,
            options=[0, 1, 2],
            index=(
                existing["scores"][dimension]
                if dimension in existing.get("scores", {})
                else None
            ),
            horizontal=True,
            key=f"score_{example_id}_{dimension}",
        )

    notes = st.text_area(
        "Reviewer notes",
        value=existing.get("notes", ""),
        placeholder=(
            "Example: The model changed the speaker's perspective "
            "or introduced an unsupported commitment."
        ),
        height=120,
        key=f"notes_{example_id}",
    )

    submitted = st.form_submit_button(
        "Save evaluation",
        use_container_width=True,
    )

    if submitted:

        total_score = sum(scores.values())

        st.session_state.reviews[example_id] = {
            "example_id": example_id,
            "tone": example.get("tone"),
            "input": example.get("input"),
            "generated_output": example.get("generated_output"),
            "scores": scores,
            "total_score": total_score,
            "maximum_score": 10,
            "notes": notes,
            "reviewed": True,
        }

        save_reviews(st.session_state.reviews)

        st.success(
            f"Evaluation saved! Score: {total_score}/10"
        )


# ============================================================
# REVIEW SUMMARY
# ============================================================

st.divider()

st.markdown("### Current review status")

if example_id in st.session_state.reviews:

    current_review = st.session_state.reviews[example_id]

    st.metric(
        "Current example score",
        f"{current_review['total_score']}/10",
    )

    st.caption("This example has been reviewed.")

else:
    st.warning("This example has not been saved yet.")

st.caption(
    f"Results are saved locally to: {OUTPUT_FILE}"
)
