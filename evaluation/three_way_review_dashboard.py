
import json
from pathlib import Path

import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT / "evaluation" /
    "thoughtfilter_three_way_comparison.json"
)

OUTPUT_FILE = (
    ROOT / "evaluation" /
    "three_way_human_review.json"
)

DIMENSIONS = [
    "Meaning preservation",
    "Perspective preservation",
    "Factual consistency",
    "Tone accuracy",
    "Question and intent preservation",
    "Urgency and detail preservation",
    "Gratitude and commitment preservation",
]

MODELS = {
    "base_qwen3_output": "Base Qwen3-4B",
    "experiment_01_output": "Experiment 01",
    "experiment_02_output": "Experiment 02",
}

MAX_SCORE = len(DIMENSIONS) * 2


# ============================================================
# DATA LOADING
# ============================================================

def load_comparison():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    data = json.loads(
        INPUT_FILE.read_text(encoding="utf-8")
    )

    results = data.get("results", [])

    if not results:
        raise ValueError("No evaluation results found.")

    for item in results:
        for key in [
            "base_qwen3_output",
            "experiment_01_output",
            "experiment_02_output",
        ]:
            if not item.get(key):
                raise ValueError(
                    f"Missing output in example "
                    f'{item.get("example")}: {key}'
                )

    return data


def load_reviews():

    if not OUTPUT_FILE.exists():
        return {}

    data = json.loads(
        OUTPUT_FILE.read_text(encoding="utf-8")
    )

    return data.get("reviews", {})


def save_reviews(reviews):

    data = {
        "project": "ThoughtFilter-1.0",
        "evaluation_file": INPUT_FILE.name,
        "dimensions": DIMENSIONS,
        "scoring_scale": {
            "0": "Failed",
            "1": "Partially preserved",
            "2": "Fully preserved",
        },
        "maximum_score_per_model": MAX_SCORE,
        "reviews": reviews,
    }

    OUTPUT_FILE.write_text(
        json.dumps(
            data,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ThoughtFilter Three-Way Evaluation",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 ThoughtFilter-1.0")
st.subheader("Three-Way Human Evaluation")

st.caption(
    "Compare Base Qwen3-4B, Experiment 01 and "
    "Experiment 02 using the same held-out examples."
)

st.info(
    "Scoring: 0 = Failed | 1 = Partially preserved | "
    "2 = Fully preserved. Evaluate each model independently."
)


# ============================================================
# LOAD DATA
# ============================================================

try:
    comparison = load_comparison()
    saved_reviews = load_reviews()

except Exception as error:
    st.error(f"Unable to load evaluation data: {error}")
    st.stop()


examples = comparison["results"]
total = len(examples)


# ============================================================
# SESSION STATE
# ============================================================

if "reviews" not in st.session_state:
    st.session_state.reviews = saved_reviews

if "current_index" not in st.session_state:
    st.session_state.current_index = 0

index = max(
    0,
    min(st.session_state.current_index, total - 1),
)

st.session_state.current_index = index

example = examples[index]
example_id = str(example["example"])


# ============================================================
# REVIEW PROGRESS
# ============================================================

reviews = st.session_state.reviews

completed = sum(
    1
    for review in reviews.values()
    if all(
        model in review
        for model in MODELS.values()
    )
)

st.progress(
    completed / total,
    text=f"Fully reviewed: {completed}/{total} examples",
)

c1, c2, c3 = st.columns(3)

c1.metric("Total examples", total)
c2.metric("Fully reviewed", completed)
c3.metric("Remaining", total - completed)

st.divider()


# ============================================================
# NAVIGATION
# ============================================================

previous_col, middle_col, next_col = st.columns([1, 2, 1])

with previous_col:
    if st.button(
        "← Previous",
        disabled=index == 0,
        use_container_width=True,
    ):
        st.session_state.current_index -= 1
        st.rerun()

with middle_col:
    st.markdown(
        f"<h3 style='text-align:center'>"
        f"Example {index + 1} / {total}</h3>",
        unsafe_allow_html=True,
    )

with next_col:
    if st.button(
        "Next →",
        disabled=index == total - 1,
        use_container_width=True,
    ):
        st.session_state.current_index += 1
        st.rerun()


# ============================================================
# ORIGINAL MESSAGE
# ============================================================

st.markdown("### Original message")

st.write(f"**Tone:** {example['tone']}")
st.write(f"**Context:** {example['context']}")

st.info(example["input"])

st.markdown("### Reference output")
st.success(example["expected_output"])

st.divider()


# ============================================================
# THREE-WAY OUTPUT COMPARISON
# ============================================================

st.markdown("### Model outputs")

columns = st.columns(3)

for column, (key, model_name) in zip(
    columns,
    MODELS.items(),
):
    with column:
        st.markdown(f"#### {model_name}")
        st.write(example[key])


st.divider()


# ============================================================
# HUMAN SCORING
# ============================================================

st.markdown("### Independent model assessment")

st.caption(
    "Score all seven dimensions for each model. "
    "Do not rank models based only on writing style."
)

existing = reviews.get(example_id, {})

with st.form(key=f"review_{example_id}"):

    new_review = {}

    for key, model_name in MODELS.items():

        previous = existing.get(model_name, {})

        st.markdown(f"### {model_name}")

        scores = {}

        for dimension in DIMENSIONS:

            previous_score = previous.get(
                "scores", {}
            ).get(dimension)

            options = [
                "Not scored",
                "0 — Failed",
                "1 — Partially preserved",
                "2 — Fully preserved",
            ]

            selected_index = (
                previous_score + 1
                if previous_score in [0, 1, 2]
                else 0
            )

            selected = st.radio(
                dimension,
                options=options,
                index=selected_index,
                horizontal=True,
                key=(
                    f"{example_id}_{key}_{dimension}"
                ),
            )

            scores[dimension] = (
                options.index(selected) - 1
                if selected != "Not scored"
                else None
            )

        valid_scores = [
            value
            for value in scores.values()
            if value is not None
        ]

        total_score = (
            sum(valid_scores)
            if len(valid_scores) == len(DIMENSIONS)
            else None
        )

        st.caption(
            f"Score: {total_score}/{MAX_SCORE}"
            if total_score is not None
            else "Complete all seven scores"
        )

        notes = st.text_area(
            f"Reviewer notes — {model_name}",
            value=previous.get("notes", ""),
            key=f"notes_{example_id}_{key}",
        )

        new_review[model_name] = {
            "scores": scores,
            "total_score": total_score,
            "maximum_score": MAX_SCORE,
            "notes": notes,
            "reviewed": (
                len(valid_scores) == len(DIMENSIONS)
            ),
        }

        st.divider()

    submitted = st.form_submit_button(
        "Save all three model reviews",
        use_container_width=True,
    )

    if submitted:

        st.session_state.reviews[example_id] = (
            new_review
        )

        save_reviews(st.session_state.reviews)

        st.success(
            f"Reviews saved for example {example_id}."
        )

        st.rerun()


# ============================================================
# SUMMARY
# ============================================================

st.divider()
st.markdown("### Review summary")

for model_name in MODELS.values():

    scores = []

    for review in reviews.values():

        model_review = review.get(model_name, {})

        score = model_review.get("total_score")

        if score is not None:
            scores.append(score)

    if scores:
        st.write(
            f"**{model_name}:** "
            f"{sum(scores)}/{len(scores) * MAX_SCORE} "
            f"across {len(scores)} reviewed examples"
        )
    else:
        st.write(
            f"**{model_name}:** No completed reviews yet."
        )


st.caption(
    f"Review data: {OUTPUT_FILE.name}"
)
