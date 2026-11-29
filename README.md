\# ThoughtFilter-1.0



\*\*An AI-powered communication rewriting model fine-tuned with QLoRA.\*\*



ThoughtFilter-1.0 is an independently developed communication refinement system built on top of \*\*Qwen3-4B\*\*. It uses supervised fine-tuning with Quantised Low-Rank Adaptation (QLoRA) to rewrite messages in different communication tones while aiming to preserve the original meaning, intent, perspective and factual details.



\## Project objectives



\- Refine written communication into a requested tone.

\- Preserve the original speaker's perspective.

\- Maintain questions, commitments, deadlines and important conditions.

\- Avoid inventing facts or commitments.

\- Provide local inference through a FastAPI service.



\## Supported communication tones



\- Professional

\- Friendly

\- Corporate

\- Confident



\## Architecture



```text

User Input

&#x20;   |

&#x20;   v

FastAPI Inference API

&#x20;   |

&#x20;   v

Input Validation (Pydantic)

&#x20;   |

&#x20;   v

Prompt Construction

&#x20;   |

&#x20;   v

Qwen3-4B Base Model

&#x20;   |

&#x20;   +-- 4-bit NF4 Quantisation

&#x20;   |

&#x20;   +-- ThoughtFilter Experiment 02 LoRA Adapter

&#x20;   |

&#x20;   v

Text Generation

&#x20;   |

&#x20;   v

Rewritten Message (JSON)

```



\## Technology stack



| Component | Technology |

|---|---|

| Base model | Qwen/Qwen3-4B |

| Fine-tuning | QLoRA |

| Adapter framework | PEFT |

| Quantisation | bitsandbytes NF4 |

| Deep learning | PyTorch |

| Model framework | Hugging Face Transformers |

| Inference API | FastAPI |

| Request validation | Pydantic |

| ASGI server | Uvicorn |

| Model format | Safetensors |



\## Training configuration



The current Experiment 02 training run recorded the following configuration:



| Metric | Value |

|---|---:|

| Training examples | 72 |

| Supervised tokens | 1,747 |

| Epochs recorded | 1 |

| Optimizer steps | 18 |

| Learning rate | 0.0002 |

| Average example loss | 1.331022 |

| Quantisation | 4-bit NF4 |

| LoRA rank | 8 |

| LoRA alpha | 16 |



Training loss is a training diagnostic and does not independently establish model quality or generalisation.



\## Evaluation results



Three configurations were compared using eight held-out examples:



\- Base Qwen3-4B

\- Experiment 01

\- Experiment 02



\### Human evaluation



| Model | Score | Percentage |

|---|---:|---:|

| Base Qwen3-4B | 101/112 | 90.18% |

| Experiment 01 | 101/112 | 90.18% |

| Experiment 02 | 107/112 | 95.54% |



The human review used seven dimensions, each scored from 0 to 2:



1\. Meaning preservation

2\. Perspective preservation

3\. Factual consistency

4\. Tone accuracy

5\. Question and intent preservation

6\. Urgency and detail preservation

7\. Gratitude and commitment preservation



\### Automated quality audit



The V2 rule-based diagnostic audit reported zero potential-issue flags for all three configurations.



This is a diagnostic result, not proof of semantic correctness.



\### Evaluation limitations



\- Only eight held-out examples were evaluated.

\- Human evaluation was performed by one reviewer.

\- The seven dimensions were equally weighted.

\- Exact input-text overlap checking found zero overlaps between the 72 training examples and eight held-out inputs.

\- Paraphrased or semantic overlap has not been ruled out.

\- Larger, diverse and independently reviewed evaluation datasets are required.



\*\*Experiment 02 is the current research candidate, not a production-certified model.\*\*



\## Hardware and development environment



The model was developed and tested using:



\- NVIDIA RTX 3050 Laptop GPU (4 GB VRAM)

\- Windows 11 with WSL2 Ubuntu

\- Python 3.12

\- PyTorch 2.11.0+cu128

\- 4-bit NF4 quantisation



The recorded inference validation generated eight outputs with approximately 2.61 GB peak GPU allocation. Actual memory requirements depend on the hardware, software environment and workload.



\## Installation



\### 1. Clone the repository



```bash

git clone https://github.com/Drjaickal/thoughtfilter-1.0.git

cd thoughtfilter-1.0

```



\### 2. Create a virtual environment



```bash

python -m venv .venv

```



Activate it on Linux:



```bash

source .venv/bin/activate

```



Activate it on Windows PowerShell:



```powershell

.venv\\Scripts\\Activate.ps1

```



\### 3. Install PyTorch



Install a PyTorch build compatible with your operating system, CUDA version and GPU using the official PyTorch installation instructions.



\### 4. Install project dependencies



```bash

pip install -r requirements.txt

```



\### 5. Obtain the model adapter



The trained adapter is not included in this repository. You must obtain the compatible Experiment 02 adapter separately and place it at:



```text

model/thoughtfilter-1.0/experiment-02/final\_adapter/

```



The adapter must contain the required PEFT adapter and tokenizer files.



The base model is:



```text

Qwen/Qwen3-4B

```



Access to the base model and adapter must comply with their respective licences and terms.



\## Run the inference API



Start the service from the project root:



```bash

uvicorn inference.api:app --host 127.0.0.1 --port 8000 --workers 1

```



API documentation:



```text

http://127.0.0.1:8000/docs

```



Health endpoint:



```text

GET http://127.0.0.1:8000/health

```



\## API usage



\### Rewrite endpoint



```http

POST /rewrite

Content-Type: application/json

```



Example request:



```json

{

&#x20; "message": "I have completed the first phase, but I need more time for the remaining work.",

&#x20; "tone": "Professional",

&#x20; "context": "Project communication"

}

```



Example response:



```json

{

&#x20; "rewritten\_message": "I have completed the first phase of the project, but I will require additional time to complete the remaining work.",

&#x20; "tone": "Professional",

&#x20; "model": "ThoughtFilter-1.0",

&#x20; "generation\_time\_seconds": 12.227

}

```



The response is an illustrative result from local inference testing; generation time varies by hardware and workload.



\## Project structure



```text

thoughtfilter-1.0/

|

|-- inference/

|   |-- api.py

|   |-- evaluate\_experiment\_02.py

|   |-- test\_experiment\_02.py

|

|-- scripts/

|   |-- train\_thoughtfilter.py

|   |-- prepare\_qwen3\_sft.py

|   |-- evaluate\_thoughtfilter.py

|   |-- evaluate\_thoughtfilter\_three\_way.py

|   |-- validate\_dataset.py

|   |-- validate\_qwen3\_sft.py

|

|-- training/

|   |-- prepare\_dataset.py

|

|-- evaluation/

|   |-- THOUGHTFILTER\_MODEL\_EVALUATION\_REPORT.md

|   |-- THREE\_WAY\_QUALITY\_AUDIT\_V2.md

|   |-- evaluation scripts

|

|-- requirements.txt

|-- .gitignore

|-- README.md

```



Private datasets, generated model weights, adapters, logs and local virtual environments are intentionally excluded from the public repository.



\## Current limitations and future work



\- Expand the training dataset with more diverse communication scenarios.

\- Build a larger and independently reviewed evaluation benchmark.

\- Improve conciseness while preserving meaning.

\- Evaluate robustness across different writing styles and contexts.

\- Optimise inference latency and memory usage.

\- Integrate the inference service with the Thought Filter SaaS application.

\- Evaluate deployment options for GPU inference.



\## Responsible use



ThoughtFilter is an experimental communication assistance system. Users should review generated messages before sending them, particularly when they contain important commitments, deadlines, business terms or sensitive information.



\## Model attribution and licensing



This project uses Qwen3-4B as its base model. Refer to the official Qwen model card and licence for base-model terms:



https://huggingface.co/Qwen/Qwen3-4B



The project's code licence and the base model's licence are separate. Review the applicable terms for the base model, adapter distribution and third-party dependencies before redistribution.



\## Author



\*\*Avijit Acharya\*\*



GitHub: https://github.com/Drjaickal



\---



\*\*ThoughtFilter-1.0 — Research and development project.\*\*
