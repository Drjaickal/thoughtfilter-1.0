# ThoughtFilter-1.0 — Model Evaluation Report

**Generated:** 2026-11-28T18:00:30.897779+00:00

## 1. Project overview

ThoughtFilter-1.0 is a communication refinement model fine-tuned from Qwen3-4B using QLoRA.

The objective is to refine written communication while preserving meaning, speaker perspective, factual details, intent and requested tone.

## 2. Training configuration and recorded results

| Metric | Recorded value |
|---|---:|
| Base model | Qwen/Qwen3-4B |
| Training examples | 72 |
| Supervised tokens | 1747 |
| Epochs recorded | 1 |
| Optimizer steps | 18 |
| Learning rate | 0.0002 |
| Average example loss | 1.3310221482275262 |
| Fine-tuning method | QLoRA |
| Quantization | 4-bit NF4 |
| LoRA rank | 8 |
| LoRA alpha | 16 |

Training loss is a training diagnostic and does not establish generalisation or output quality.

## 3. Held-out evaluation configuration

- Held-out examples: 8
- Models compared: 3
- Maximum new tokens: 96
- Sampling enabled: False
- Evaluation set: /mnt/e/thought-filter-model/dataset/evaluation/evaluation_examples.jsonl
- The held-out examples were kept separate from the training dataset.

## 4. Human evaluation results

Human review used seven dimensions, each scored from 0 to 2, giving a maximum of 14 points per example.

| Model | Reviewed examples | Score | Maximum | Percentage |
|---|---:|---:|---:|---:|
| Base Qwen3-4B | 8 | 101 | 112 | 90.18% |
| Experiment 01 | 8 | 101 | 112 | 90.18% |
| Experiment 02 | 8 | 107 | 112 | 95.54% |

### Evaluation dimensions

- Meaning preservation
- Perspective preservation
- Factual consistency
- Tone accuracy
- Question and intent preservation
- Urgency and detail preservation
- Gratitude and commitment preservation

### Dimension-wise scores

| Dimension | Base | Experiment 01 | Experiment 02 |
|---|---:|---:|---:|
| Meaning preservation | 14 | 14 | 16 |
| Perspective preservation | 14 | 15 | 16 |
| Factual consistency | 16 | 14 | 16 |
| Tone accuracy | 13 | 16 | 14 |
| Question and intent preservation | 15 | 14 | 16 |
| Urgency and detail preservation | 14 | 13 | 15 |
| Gratitude and commitment preservation | 15 | 15 | 14 |

Human evaluation is a rubric-based assessment on a small held-out set. It is not an independent multi-rater benchmark.

## 5. Automated quality audit — V2

The V2 evaluator performs rule-based diagnostic checks. It does not establish semantic correctness.

| Model | Outputs | Flagged outputs | Potential issues | Warnings |
|---|---:|---:|---:|---:|
| Base Qwen3-4B | 8 | 2 | 0 | 2 |
| Experiment 01 | 8 | 1 | 0 | 1 |
| Experiment 02 | 8 | 1 | 0 | 1 |

### Informational warning breakdown

**Base Qwen3-4B**
- LOW_LEXICAL_OVERLAP_REVIEW_MEANING: 1
- OUTPUT_IDENTICAL_TO_INPUT: 1

**Experiment 01**
- OUTPUT_IDENTICAL_TO_INPUT: 1

**Experiment 02**
- OUTPUT_IDENTICAL_TO_INPUT: 1

Potential issues and informational warnings must be interpreted in context. Absence of flags does not prove that an output is correct.

## 6. Notable qualitative observations

### Example 4 — commitment and limitation preservation

All three models returned the original sentence unchanged:

> I can deliver the first part, but I cannot guarantee the remaining work by Friday.

This preserves the delivery commitment, limitation and deadline. Identical output is not automatically a failure.

### Example 7 — gratitude and perspective preservation

The Base Qwen3-4B output reversed the conversational perspective by responding as the recipient of gratitude.

Experiment 01 and Experiment 02 preserved the original gratitude intent more closely according to the recorded human review.

## 7. Current model selection

**Experiment 02 is the current candidate for further evaluation.**

Reasons:

- It achieved the highest recorded human-review score among the three evaluated models.
- Its outputs received no potential-issue flags in the V2 rule-based audit.
- Its recorded training run used 72 examples and completed 18 optimizer steps without the previously reported GPU out-of-memory issue.

This selection is provisional. The current evaluation does not establish broad generalisation or production readiness.

## 8. Limitations

- Only eight held-out examples were used for the three-way human evaluation.
- Human scoring was performed by one reviewer using a structured rubric.
- The seven dimensions were equally weighted.
- Rule-based diagnostics can produce false positives and false negatives.
- Lexical overlap does not establish semantic similarity.
- One recorded training-history entry is available; a full loss curve cannot be inferred from it.
- Larger, diverse and independently reviewed test sets are required before making broader quality claims.

## 9. Conclusion

Experiment 02 is the strongest current candidate based on the recorded human-review results and the current automated diagnostic audit.

Further evaluation should focus on meaning preservation, speaker perspective, factual consistency, question intent, urgency, gratitude and tone across a larger held-out dataset.

---

**Report status:** Research and development evaluation. Not a production certification or independent benchmark.
