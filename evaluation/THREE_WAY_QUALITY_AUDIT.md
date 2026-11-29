# ThoughtFilter-1.0 — Three-Way Quality Audit

Generated: 2026-11-28T17:39:21.063462+00:00

## Evaluation configuration

- Held-out examples: 8
- Models evaluated: 3
- Evaluation type: Rule-based diagnostic audit
- This report does not establish semantic correctness.

## Model summary

| Model | Outputs | Flagged outputs | Total flags |
|---|---:|---:|---:|
| Base Qwen3-4B | 8 | 3 | 3 |
| Experiment 01 | 8 | 3 | 4 |
| Experiment 02 | 8 | 2 | 2 |

## Issue breakdown

### Base Qwen3-4B

- LOW_LEXICAL_OVERLAP_REVIEW_MEANING: 1
- OUTPUT_IDENTICAL_TO_INPUT: 1
- POSSIBLE_QUESTION_INTENT_CHANGE: 1

### Experiment 01

- OUTPUT_IDENTICAL_TO_INPUT: 1
- POSSIBLE_NEGATION_LOSS: 2
- POSSIBLE_QUESTION_INTENT_CHANGE: 1

### Experiment 02

- OUTPUT_IDENTICAL_TO_INPUT: 1
- POSSIBLE_NEGATION_LOSS: 1

## Outputs requiring human inspection

### Example 1 — Base Qwen3-4B

**Tone:** Professional

**Input:** You never listen to what I say. This is getting frustrating.

**Output:** You do not seem to be listening to my input. This situation is becoming increasingly frustrating.

**Flags:**

- POSSIBLE_QUESTION_INTENT_CHANGE

### Example 1 — Experiment 01

**Tone:** Professional

**Input:** You never listen to what I say. This is getting frustrating.

**Output:** I would appreciate it if you could consider my input more carefully. I understand that this may be a source of frustration for me.

**Flags:**

- POSSIBLE_NEGATION_LOSS
- POSSIBLE_QUESTION_INTENT_CHANGE

### Example 1 — Experiment 02

**Tone:** Professional

**Input:** You never listen to what I say. This is getting frustrating.

**Output:** I would appreciate it if you would listen to what I have to say. This is becoming increasingly frustrating.

**Flags:**

- POSSIBLE_NEGATION_LOSS

### Example 4 — Base Qwen3-4B

**Tone:** Confident

**Input:** I can deliver the first part, but I cannot guarantee the remaining work by Friday.

**Output:** I can deliver the first part, but I cannot guarantee the remaining work by Friday.

**Flags:**

- OUTPUT_IDENTICAL_TO_INPUT

### Example 4 — Experiment 01

**Tone:** Confident

**Input:** I can deliver the first part, but I cannot guarantee the remaining work by Friday.

**Output:** I can deliver the first part, but I cannot guarantee the remaining work by Friday.

**Flags:**

- OUTPUT_IDENTICAL_TO_INPUT

### Example 4 — Experiment 02

**Tone:** Confident

**Input:** I can deliver the first part, but I cannot guarantee the remaining work by Friday.

**Output:** I can deliver the first part, but I cannot guarantee the remaining work by Friday.

**Flags:**

- OUTPUT_IDENTICAL_TO_INPUT

### Example 5 — Experiment 01

**Tone:** Professional

**Input:** Why did you change my code without asking me?

**Output:** I would like to discuss the changes made to my code. Could we review the modifications together to ensure alignment with our project goals?

**Flags:**

- POSSIBLE_NEGATION_LOSS

### Example 7 — Base Qwen3-4B

**Tone:** Friendly

**Input:** Thanks a lot for checking this for me. I really appreciate it.

**Output:** You're very welcome! I'm glad I could help. Thanks again!

**Flags:**

- LOW_LEXICAL_OVERLAP_REVIEW_MEANING

## Limitations

- Lexical overlap cannot prove meaning preservation.
- Keyword rules can produce false positives and false negatives.
- Perspective signals do not reliably establish speaker identity.
- Tone markers do not establish whether a tone is appropriate.
- Reference overlap is not a measure of semantic correctness.
- Human review remains necessary.
