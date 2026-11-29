
import json
import time
import urllib.request
import urllib.error

from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "dataset" / "evaluation" / "evaluation_examples.jsonl"
OUTPUT_FILE = ROOT / "evaluation" / "baseline_results.jsonl"

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:3b"


# ============================================================
# GENERATE MODEL RESPONSE
# ============================================================

def generate_response(example):

    system_prompt = (
        "You are ThoughtFilter, an expert communication rewriting assistant. "

        "Your task is to rewrite the user's message in the requested tone. "

        "STRICT RULES: "

        "1. Preserve the original meaning and communication intent. "
        "2. Preserve the speaker's identity and perspective. "
        "3. Preserve who performed each action and who received it. "
        "4. Never reverse the roles of the speaker and recipient. "
        "5. Never invent facts, events, explanations or circumstances. "
        "6. Never add promises, commitments or offers. "
        "7. Never remove important conditions, limitations or uncertainty. "
        "8. Do not change questions into statements or statements into questions. "
        "9. Change the wording and tone, not the underlying facts. "
        "10. Do not answer the original message or explain your rewrite. "

        "TONE GUIDELINES: "

        "Professional: Clear, respectful and constructive. "
        "Corporate: Formal, diplomatic and business-appropriate. "
        "Friendly: Warm, natural and approachable. "
        "Confident: Direct, assertive and respectful. "

        "Return only the rewritten message."
    )

    user_prompt = (
        f"Requested tone: {example['tone']}\n"
        f"Communication context: {example['context']}\n\n"
        f"Original message:\n{example['input']}\n\n"
        "Rewrite this message according to the instructions. "
        "Preserve its original meaning and perspective."
    )

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_predict": 160,
            "num_ctx": 2048
        }
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    start = time.perf_counter()

    with urllib.request.urlopen(request, timeout=300) as response:
        result = json.loads(
            response.read().decode("utf-8")
        )

    elapsed = time.perf_counter() - start

    content = (
        result.get("message", {})
        .get("content", "")
        .strip()
    )

    if not content:
        raise ValueError("Model returned an empty response.")

    return content, round(elapsed, 2)


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {INPUT_FILE}"
        )

    examples = [
        json.loads(line)
        for line in INPUT_FILE.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    if not examples:
        raise ValueError("Evaluation dataset contains no examples.")

    results = []

    print("\n" + "=" * 55)
    print("THOUGHT FILTER — BASELINE EVALUATION")
    print("=" * 55)

    print(f"Model: {MODEL}")
    print(f"Total examples: {len(examples)}")
    print("=" * 55 + "\n")

    for index, example in enumerate(examples, start=1):

        print(
            f"[{index}/{len(examples)}] "
            f"Testing {example['tone']}..."
        )

        try:

            generated, elapsed = generate_response(example)

            result = {
                **example,
                "generated_output": generated,
                "elapsed_seconds": elapsed,
                "status": "success"
            }

            print(f"Generated: {generated}")
            print(f"Time: {elapsed}s\n")

        except Exception as error:

            result = {
                **example,
                "generated_output": "",
                "status": "failed",
                "error": str(error)
            }

            print(f"ERROR: {error}\n")

        results.append(result)

    # Save evaluation results

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        for result in results:

            file.write(
                json.dumps(
                    result,
                    ensure_ascii=False
                ) + "\n"
            )

    # Evaluation summary

    successful = sum(
        result["status"] == "success"
        for result in results
    )

    failed = len(results) - successful

    completion_rate = (
        successful / len(results)
    ) * 100

    print("\n" + "=" * 55)
    print("BASELINE EVALUATION REPORT")
    print("=" * 55)

    print(f"Model: {MODEL}")
    print(f"Total examples: {len(results)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Completion rate: {completion_rate:.1f}%")

    print(f"\nResults saved: {OUTPUT_FILE}")

    print("=" * 55)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
