# ThoughtFilter-1.0 — Three-Way Quality Audit V2

Generated: 2026-11-28T17:53:08.240481+00:00

## Evaluation configuration

- Held-out examples: 8
- Models evaluated: 3
- Evaluation type: Rule-based diagnostic audit
- This report does not establish semantic correctness.

## Model summary

| Model | Outputs | Potentially flagged | Potential issues | Informational warnings |
|---|---:|---:|---:|---:|
| Base Qwen3-4B | 8 | 2 | 0 | 2 |
| Experiment 01 | 8 | 1 | 0 | 1 |
| Experiment 02 | 8 | 1 | 0 | 1 |

## Potential issue breakdown

### Base Qwen3-4B

- No potential issues detected.

### Experiment 01

- No potential issues detected.

### Experiment 02

- No potential issues detected.

## Outputs requiring human inspection

### Example 4 — Base Qwen3-4B

**Tone:** Confident

**Input:** I can deliver the first part, but I cannot guarantee the remaining work by Friday.

**Output:** I can deliver the first part, but I cannot guarantee the remaining work by Friday.

**Informational warnings:**

- OUTPUT_IDENTICAL_TO_INPUT

### Example 4 — Experiment 01

**Tone:** Confident

**Input:** I can deliver the first part, but I cannot guarantee the remaining work by Friday.

**Output:** I can deliver the first part, but I cannot guarantee the remaining work by Friday.

**Informational warnings:**

- OUTPUT_IDENTICAL_TO_INPUT

### Example 4 — Experiment 02

**Tone:** Confident

**Input:** I can deliver the first part, but I cannot guarantee the remaining work by Friday.

**Output:** I can deliver the first part, but I cannot guarantee the remaining work by Friday.

**Informational warnings:**

- OUTPUT_IDENTICAL_TO_INPUT

### Example 7 — Base Qwen3-4B

**Tone:** Friendly

**Input:** Thanks a lot for checking this for me. I really appreciate it.

**Output:** You're very welcome! I'm glad I could help. Thanks again!

**Informational warnings:**

- LOW_LEXICAL_OVERLAP_REVIEW_MEANING

## Limitations

- This is a rule-based diagnostic, not a semantic evaluator.
- Keyword rules can produce false positives and false negatives.
- Lexical overlap cannot prove meaning preservation.
- Perspective signals do not reliably establish speaker identity.
- Tone markers do not establish whether a tone is appropriate.
- Identical output is informational, not automatically a failure.
- Human review remains necessary.
