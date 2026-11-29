
"""
ThoughtFilter-1.0
FastAPI Inference Service
Base: Qwen/Qwen3-4B
Adapter: Experiment 02
"""

import hmac
import os

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
import gc
import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from pydantic import BaseModel, Field, field_validator
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import PeftModel


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

THOUGHTFILTER_API_KEY = os.getenv("THOUGHTFILTER_API_KEY")

MODEL_ID = "Qwen/Qwen3-4B"

ADAPTER_PATH = (
    ROOT / "model/thoughtfilter-1.0/experiment-02/final_adapter"
)

MAX_NEW_TOKENS = 96

ALLOWED_TONES = {
    "Professional",
    "Friendly",
    "Corporate",
    "Confident",
}

SYSTEM_PROMPT = """You are ThoughtFilter, an AI communication rewriting assistant.

Your task is to rewrite the user's message in the requested tone.

Rules:
1. Preserve the original meaning and intent.
2. Preserve the speaker's perspective and point of view.
3. Never invent facts, dates, deadlines, promises or commitments.
4. Do not remove important information or conditions.
5. Do not change a question into a statement or vice versa.
6. Follow the requested tone without changing the underlying meaning.
7. Return only the rewritten message.
8. Do not explain your changes."""


# --------------------------------------------------
# LOGGING AND SHARED MODEL STATE
# --------------------------------------------------

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("thoughtfilter")

tokenizer = None
model = None
model_loaded = False

# Only one GPU generation at a time.
inference_lock = threading.Lock()


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

def load_model():

    global tokenizer, model, model_loaded

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is unavailable.")

    if not ADAPTER_PATH.is_dir():
        raise FileNotFoundError(
            f"Adapter directory not found: {ADAPTER_PATH}"
        )

    logger.info("Loading ThoughtFilter tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        str(ADAPTER_PATH),
        trust_remote_code=True,
    )

    if tokenizer.eos_token_id is None:
        raise RuntimeError("Tokenizer EOS token is missing.")

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info("Configuring 4-bit NF4...")

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    logger.info("Loading Qwen3-4B base model...")

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=quant_config,
        dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    try:
        logger.info("Attaching Experiment 02 adapter...")

        model = PeftModel.from_pretrained(
            base_model,
            str(ADAPTER_PATH),
            is_trainable=False,
        )

        model.eval()

    except Exception:
        del base_model
        raise

    model_loaded = True

    logger.info("ThoughtFilter-1.0 is ready.")


# --------------------------------------------------
# APPLICATION LIFECYCLE
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    global model, tokenizer, model_loaded

    logger.info("Starting ThoughtFilter-1.0 API...")

    try:
        load_model()
    except Exception:
        logger.exception("Model startup failed.")
        model_loaded = False
        raise

    yield

    logger.info("Shutting down ThoughtFilter-1.0...")

    model_loaded = False

    with inference_lock:
        model = None
        tokenizer = None

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="ThoughtFilter-1.0 API",
    description=(
        "AI-powered communication rewriting "
        "using a fine-tuned Qwen3-4B model."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------
# REQUEST AND RESPONSE SCHEMAS
# --------------------------------------------------

class RewriteRequest(BaseModel):

    message: str = Field(
        min_length=1,
        max_length=3000,
        description="Original message to rewrite.",
    )

    tone: str = Field(
        default="Professional",
        description="Desired communication tone.",
    )

    context: str = Field(
        default="General communication",
        max_length=500,
        description="Communication context.",
    )

    @field_validator("message")
    @classmethod
    def validate_message(cls, value):

        if not value.strip():
            raise ValueError("Message cannot contain only whitespace.")

        return value

    @field_validator("context")
    @classmethod
    def validate_context(cls, value):

        if not value.strip():
            raise ValueError("Context cannot contain only whitespace.")

        return value.strip()


class RewriteResponse(BaseModel):

    rewritten_message: str
    tone: str
    model: str
    generation_time_seconds: float

def verify_api_key(
    authorization: str | None = Header(default=None),
):
    if not THOUGHTFILTER_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="Inference authentication is not configured.",
        )

    parts = authorization.split(" ", 1) if authorization else []

    if (
        len(parts) != 2
        or parts[0].lower() != "bearer"
        or not hmac.compare_digest(
            parts[1].strip(),
            THOUGHTFILTER_API_KEY,
        )
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API credentials.",
        )
# --------------------------------------------------
# ROUTES
# --------------------------------------------------

@app.get("/")
def root():

    return {
        "project": "ThoughtFilter-1.0",
        "status": "running",
        "model": MODEL_ID,
    }


@app.get("/health")
def health():

    return {
        "status": "healthy" if model_loaded else "unavailable",
        "model_loaded": model_loaded,
        "gpu_available": torch.cuda.is_available(),
    }


@app.post(
    "/rewrite",
    response_model=RewriteResponse,
    dependencies=[Depends(verify_api_key)],
)
def rewrite(request: RewriteRequest):

    global model, tokenizer

    if not model_loaded or model is None or tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not ready.",
        )

    if request.tone not in ALLOWED_TONES:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Unsupported tone.",
                "allowed_tones": sorted(ALLOWED_TONES),
            },
        )

    user_prompt = f"""Instruction:
Rewrite the message while preserving its original meaning.

Requested tone:
{request.tone}

Context:
{request.context}

Original message:
{request.message}"""

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": user_prompt,
        },
    ]

    encoded = None
    input_ids = None
    generated = None
    new_tokens = None

    with inference_lock:

        try:

            encoded = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=True,
                return_tensors="pt",
            )

            input_ids = encoded["input_ids"].to("cuda")

            torch.cuda.synchronize()
            start_time = time.perf_counter()

            with torch.inference_mode():

                generated = model.generate(
                    input_ids=input_ids,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                )

            torch.cuda.synchronize()

            elapsed = time.perf_counter() - start_time

            new_tokens = generated[
                0,
                input_ids.shape[1]:
            ]

            answer = tokenizer.decode(
                new_tokens,
                skip_special_tokens=True,
            ).strip()

            if not answer:
                raise RuntimeError(
                    "Model returned an empty response."
                )

            return RewriteResponse(
                rewritten_message=answer,
                tone=request.tone,
                model="ThoughtFilter-1.0",
                generation_time_seconds=round(elapsed, 3),
            )

        except Exception as error:

            logger.exception("ThoughtFilter inference failed.")

            raise HTTPException(
                status_code=500,
                detail="An internal inference error occurred.",
            ) from error

        finally:

            # Explicit cleanup instead of modifying locals().
            del new_tokens
            del generated
            del input_ids
            del encoded

            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
