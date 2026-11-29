# <img src="https://img.shields.io/badge/ThoughtFilter-1.0-6C5CE7?style=for-the-badge&logo=probot&logoColor=white" alt="ThoughtFilter-1.0" />

<p align="center">
  <strong>Make every message sound like you — only clearer.</strong><br/>
  An experimental AI communication refinement model fine-tuned with QLoRA on Qwen3-4B.
</p>

<p align="center">
  <a href="https://github.com/Drjaickal/thoughtfilter-1.0"><img src="https://img.shields.io/badge/Project-Open%20Source-2ea44f?style=flat-square&logo=github" alt="Project" /></a>
  <img src="https://img.shields.io/badge/Base%20Model-Qwen3--4B-7B68EE?style=flat-square" alt="Base model" />
  <img src="https://img.shields.io/badge/Fine--tuning-QLoRA-0A9396?style=flat-square" alt="QLoRA" />
  <img src="https://img.shields.io/badge/Inference-FastAPI-009688?style=flat-square&logo=fastapi" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Status-Research%20Preview-orange?style=flat-square" alt="Research preview" />
</p>

<p align="center">
  <a href="#-what-it-does">Overview</a> ·
  <a href="#-how-it-works">Architecture</a> ·
  <a href="#-evaluation-snapshot">Evaluation</a> ·
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-api">API</a> ·
  <a href="#-roadmap">Roadmap</a>
</p>

---

## ✨ What it does

ThoughtFilter-1.0 rewrites a message in a requested communication tone while aiming to preserve the **meaning, intent, point of view and factual details** of the original.

It is not intended to write a different message on your behalf. The goal is to make the message clearer without silently changing what you meant.

<table>
  <tr>
    <td width="50%">
      <h3>🎯 Tone-aware rewriting</h3>
      Switch between four supported communication styles.
    </td>
    <td width="50%">
      <h3>🧭 Meaning preservation</h3>
      Preserve conditions, questions, deadlines and commitments.
    </td>
  </tr>
  <tr>
    <td>
      <h3>🛡️ Fact-conscious prompting</h3>
      Explicitly instruct the model not to invent facts or promises.
    </td>
    <td>
      <h3>⚡ Local inference API</h3>
      Serve the fine-tuned model through a FastAPI endpoint.
    </td>
  </tr>
</table>

### Four communication tones

| Tone | Intended style |
|---|---|
| **Professional** | Clear, respectful and workplace-ready |
| **Friendly** | Warm, natural and approachable |
| **Corporate** | Formal and business-oriented |
| **Confident** | Direct and assured |

---

## 🧠 How it works

ThoughtFilter is a **fine-tuned model**, not a foundation model trained from scratch.

The current inference path combines the Qwen3-4B base model with the Experiment 02 LoRA adapter. The base model is loaded in 4-bit NF4 quantisation.

```mermaid
flowchart TD
    A[Original message + tone + context] --> B[FastAPI endpoint]
    B --> C[Pydantic validation]
    C --> D[Prompt construction]
    D --> E[Qwen3-4B base model]
    F[4-bit NF4 quantisation] -.-> E
    G[Experiment 02 LoRA adapter] -.-> E
    E --> H[Generated rewrite]
    H --> I[JSON response]
```

### Model and serving stack

| Layer | Technology |
|---|---|
| Base model | Qwen/Qwen3-4B |
| Fine-tuning method | QLoRA |
| Adapter framework | PEFT |
| Quantisation | bitsandbytes · NF4 |
| Deep learning | PyTorch |
| Model runtime | Hugging Face Transformers |
| API | FastAPI |
| Validation | Pydantic |
| ASGI server | Uvicorn |
| Adapter weights | Safetensors |

---

## 📊 Evaluation snapshot

The current research candidate is **Experiment 02**. Three configurations were compared on eight held-out examples.

### Human review

<p align="center">
  <img src="https://img.shields.io/badge/Base%20Qwen3--4B-90.18%25-64748b?style=for-the-badge" alt="Base score 90.18%" />
  <img src="https://img.shields.io/badge/Experiment%2001-90.18%25-64748b?style=for-the-badge" alt="Experiment 01 score 90.18%" />
  <img src="https://img.shields.io/badge/Experiment%2002-95.54%25-16a34a?style=for-the-badge" alt="Experiment 02 score 95.54%" />
</p>

| Configuration | Human review score |
|---|---:|
| Base Qwen3-4B | 101 / 112 · 90.18% |
| Experiment 01 | 101 / 112 · 90.18% |
| **Experiment 02** | **107 / 112 · 95.54%** |

The review scored seven dimensions from 0 to 2: meaning, perspective, factual consistency, tone, question/intent, urgency/detail, and gratitude/commitment preservation.

### Experiment 02 training run

| Recorded metric | Value |
|---|---:|
| Training examples | 72 |
| Supervised tokens | 1,747 |
| Epochs | 1 |
| Optimizer steps | 18 |
| Learning rate | 0.0002 |
| Average example loss | 1.331022 |
| Quantisation | 4-bit NF4 |
| LoRA rank / alpha | 8 / 16 |

> **How to interpret these results:** this is an early, small-scale experiment—not a production benchmark. The held-out set contains eight examples and the human review was completed by one reviewer with equally weighted dimensions. Exact input-text overlap checking found no overlap between the 72 training messages and eight held-out inputs; semantic or paraphrased overlap has not been ruled out. The rule-based V2 audit is diagnostic, not proof of correctness. Experiment 02 is a provisional research candidate.

Full methodology, scores and limitations: [Model evaluation report](evaluation/THOUGHTFILTER_MODEL_EVALUATION_REPORT.md) · [V2 quality audit](evaluation/THREE_WAY_QUALITY_AUDIT_V2.md).

---

## 🖥️ Development and hardware

The model was developed and tested in the following environment:

- Windows 11 with WSL2 Ubuntu
- Python 3.12
- NVIDIA RTX 3050 Laptop GPU · 4 GB VRAM
- PyTorch 2.11.0+cu128
- 4-bit NF4 model loading

The eight-output inference validation recorded approximately **2.61 GB peak GPU allocation**. Actual memory use and latency vary with hardware, software versions and workload.

---

## 🚀 Quick start

> **Model files are intentionally not hosted in this repository.** The Experiment 02 adapter must be obtained separately and placed at the path shown below. The base model is downloaded from Hugging Face when the service loads.

### 1. Clone

```bash
git clone https://github.com/Drjaickal/thoughtfilter-1.0.git
cd thoughtfilter-1.0
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / WSL**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install PyTorch and dependencies

Install a PyTorch build compatible with your operating system, CUDA version and GPU using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).

Then install the project packages:

```bash
pip install -r requirements.txt
```

### 4. Place the adapter

Obtain the compatible **Experiment 02 LoRA adapter** separately and place its files in:

```text
model/
└── thoughtfilter-1.0/
    └── experiment-02/
        └── final_adapter/
            ├── adapter_config.json
            ├── adapter_model.safetensors
            └── tokenizer files...
```

The base model ID is `Qwen/Qwen3-4B`. The adapter and base model have their own licensing and distribution terms; review those terms before use or redistribution.

### 5. Start the API

From the repository root:

```bash
uvicorn inference.api:app --host 127.0.0.1 --port 8000 --workers 1
```

Open the interactive API docs at **http://127.0.0.1:8000/docs**.

---

## 🔌 API

### Available routes

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/` | Service information |
| `GET` | `/health` | Model and GPU health |
| `POST` | `/rewrite` | Rewrite a message |

### Example request

```http
POST /rewrite
Content-Type: application/json
```

```json
{
  "message": "I have completed the first phase, but I need more time for the remaining work.",
  "tone": "Professional",
  "context": "Project communication"
}
```

### Example response

```json
{
  "rewritten_message": "I have completed the first phase of the project, but I will require additional time to complete the remaining work.",
  "tone": "Professional",
  "model": "ThoughtFilter-1.0",
  "generation_time_seconds": 12.227
}
```

This response is illustrative from local inference testing. Generation time varies by hardware and workload.

**Request constraints:** message length 1–3,000 characters; context up to 500 characters; supported tones are Professional, Friendly, Corporate and Confident. The API returns HTTP 422 for unsupported tones or invalid requests, and HTTP 503 when the model is not ready.

---

## 🗂️ Repository map

```text
thoughtfilter-1.0/
├── inference/
│   ├── api.py
│   ├── evaluate_experiment_02.py
│   └── test_experiment_02.py
├── training/
│   └── prepare_dataset.py
├── scripts/
│   ├── train_thoughtfilter.py
│   ├── prepare_qwen3_sft.py
│   ├── evaluate_thoughtfilter.py
│   ├── evaluate_thoughtfilter_three_way.py
│   └── dataset and training validation tools
├── evaluation/
│   ├── THOUGHTFILTER_MODEL_EVALUATION_REPORT.md
│   ├── THREE_WAY_QUALITY_AUDIT_V2.md
│   └── evaluation scripts and reports
├── requirements.txt
├── .gitignore
└── README.md
```

Private datasets, generated model weights, adapters, logs and local virtual environments are intentionally excluded from the public repository.

---

## 🧭 Roadmap

- [ ] Expand the training set with more diverse real-world communication scenarios.
- [ ] Build a larger evaluation benchmark with independent reviewers.
- [ ] Improve conciseness while preserving intent and key details.
- [ ] Test robustness across writing styles, contexts and message lengths.
- [ ] Optimise inference latency and memory use.
- [ ] Integrate the model API with the Thought Filter SaaS application.
- [ ] Evaluate practical GPU deployment options.

---

## 🔐 Responsible use

ThoughtFilter is an experimental writing-assistance system. Review generated text before sending it—especially where messages include important commitments, deadlines, business terms or sensitive information.

## 📚 Model attribution and licensing

This project uses [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) as its base model. The project's code licence and the base model's licence are separate. Review the applicable terms for the base model, adapter distribution and third-party dependencies before redistribution.

## 👨‍💻 Author

**Avijit Acharya**  
[GitHub · @Drjaickal](https://github.com/Drjaickal)

---

<p align="center">
  <sub>ThoughtFilter-1.0 · Independent research and development project</sub><br/>
  <sub>Built to refine the message without losing the meaning.</sub>
</p>
