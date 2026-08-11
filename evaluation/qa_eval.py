"""
QA Evaluation Module

Evaluates question-answering quality by comparing model-generated answers
against reference answers using an LLM judge.

Scoring:
  1  -- Correct
  0  -- Wrong
"""

import json
import os
import re
import time
import requests
import numpy as np
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Any


# ============================================================================
# LLM API Backend Configuration
# ============================================================================

import threading
_token_counter_lock = threading.Lock()
_total_prompt_tokens = 0
_total_completion_tokens = 0

def get_token_counts():
    with _token_counter_lock:
        return _total_prompt_tokens, _total_completion_tokens

_api_backend = "aws"

_harvard_url = "https://go.apis.huit.harvard.edu/ais-openai-direct-limited-schools/v1/chat/completions"
_harvard_api_key = os.environ.get("HARVARD_API_KEY", "")
_harvard_model = "gpt-5-mini"

_aws_region = os.environ.get("AWS_REGION", "us-east-1")
_aws_bearer_token = os.environ.get("AWS_BEARER_TOKEN_BEDROCK", "")
_aws_model = "openai.gpt-oss-120b-1:0"
# Bedrock defaults to the model's max output unless inferenceConfig is set, which is slow for tiny judge outputs.
_aws_max_output_tokens = int(os.environ.get("AWS_BEDROCK_MAX_OUTPUT_TOKENS", "512"))
_aws_temperature = float(os.environ.get("AWS_BEDROCK_TEMPERATURE", "0.3"))
_aws_judge_max_output_tokens = int(os.environ.get("AWS_BEDROCK_JUDGE_MAX_OUTPUT_TOKENS", "512"))

_cf_account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "")
_cf_api_token = os.environ.get("CLOUDFLARE_API_TOKEN", "")
_cf_model = "@cf/openai/gpt-oss-120b"
_cf_max_output_tokens = 16384
_cf_temperature = 0.3


def set_api_backend(backend: str, **kwargs):
    """Switch the LLM API backend at runtime."""
    global _api_backend, _harvard_model, _aws_model, _aws_region, _aws_bearer_token
    global _cf_account_id, _cf_api_token, _cf_model

    if backend not in ("harvard", "aws", "cloudflare"):
        raise ValueError(f"Unknown backend: {backend!r}. Choose 'harvard', 'aws', or 'cloudflare'.")

    _api_backend = backend

    if backend == "harvard":
        if "harvard_model" in kwargs:
            _harvard_model = kwargs["harvard_model"]
        print(f"API backend set to: Harvard HUIT OpenAI (model: {_harvard_model})")

    elif backend == "aws":
        if "aws_model" in kwargs:
            _aws_model = kwargs["aws_model"]
        if "aws_region" in kwargs:
            _aws_region = kwargs["aws_region"]
        _aws_bearer_token = os.environ.get("AWS_BEARER_TOKEN_BEDROCK", "")
        if not _aws_bearer_token:
            print("WARNING: AWS_BEARER_TOKEN_BEDROCK env var is not set.")
        print(f"API backend set to: AWS Bedrock (model: {_aws_model}, region: {_aws_region})")

    elif backend == "cloudflare":
        _cf_account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "")
        _cf_api_token = os.environ.get("CLOUDFLARE_API_TOKEN", "")
        if not _cf_account_id or not _cf_api_token:
            print("WARNING: CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN env var not set.")
        if "cf_model" in kwargs:
            _cf_model = kwargs["cf_model"]
        print(f"API backend set to: Cloudflare Workers AI (model: {_cf_model})")


# ============================================================================
# LLM API Functions
# ============================================================================

def _api_call_harvard(prompt: str, model: str = None, max_tries: int = 10) -> Optional[str]:
    """Make an API call via Harvard HUIT OpenAI endpoint."""
    model = model or _harvard_model

    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}]
    })
    headers = {
        "Content-Type": "application/json",
        "api-key": _harvard_api_key
    }

    for attempt in range(max_tries):
        try:
            response = requests.post(_harvard_url, headers=headers, data=payload, timeout=60)
            response_dict = response.json()

            if "choices" not in response_dict:
                raise ValueError(f"API Error response: {response_dict}")

            return response_dict["choices"][0]["message"]["content"]

        except Exception as e:
            if attempt < max_tries - 1:
                wait_time = min(2 ** attempt, 30)
                print(f"Harvard API call failed (attempt {attempt + 1}/{max_tries}): {e}. Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                print(f"Harvard API call failed after {max_tries} attempts: {e}")
                return None
    return None


def _api_call_aws(
    prompt: str,
    max_tries: int = 10,
    *,
    max_output_tokens: Optional[int] = None,
) -> Optional[str]:
    """Make an API call via AWS Bedrock Converse API."""
    token = os.environ.get("AWS_BEARER_TOKEN_BEDROCK", "") or _aws_bearer_token
    if not token:
        raise ValueError("AWS_BEARER_TOKEN_BEDROCK environment variable not set")

    mt = max_output_tokens if max_output_tokens is not None else _aws_max_output_tokens
    url_endpoint = f"https://bedrock-runtime.{_aws_region}.amazonaws.com/model/{_aws_model}/converse"
    payload = {
        "messages": [{"role": "user", "content": [{"text": prompt}]}],
        "inferenceConfig": {
            "maxTokens": max(1, int(mt)),
            "temperature": _aws_temperature,
        },
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}"
    }

    for attempt in range(max_tries):
        try:
            # (connect, read): don't block forever on a stuck socket; keep read bounded for judge latency.
            response = requests.post(
                url_endpoint, json=payload, headers=headers, timeout=(15.0, 120.0)
            )
            if not response.ok:
                raise ValueError(
                    f"Bedrock HTTP {response.status_code}: {response.text[:4000]}"
                )
            result = response.json()
            content_blocks = result["output"]["message"]["content"]
            for block in content_blocks:
                if "text" in block:
                    return block["text"]
            raise ValueError(f"No text block in response: {result}")
        except Exception as e:
            if attempt < max_tries - 1:
                wait_time = min(2 ** attempt, 30)
                print(f"AWS API call failed (attempt {attempt + 1}/{max_tries}): {e}. Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                print(f"AWS API call failed after {max_tries} attempts: {e}")
                return None
    return None


def _api_call_cloudflare(
    prompt: str,
    max_tries: int = 10,
    *,
    max_output_tokens: Optional[int] = None,
) -> Optional[str]:
    """Make an API call via Cloudflare Workers AI (OpenAI-compatible)."""
    url = f"https://api.cloudflare.com/client/v4/accounts/{_cf_account_id}/ai/v1/chat/completions"
    mt = max_output_tokens if max_output_tokens is not None else _cf_max_output_tokens
    payload = {
        "model": _cf_model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max(1, int(mt)),
        "temperature": _cf_temperature,
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {_cf_api_token}",
    }

    for attempt in range(max_tries):
        try:
            response = requests.post(url, json=payload, headers=headers, timeout=(15.0, 120.0))
            if not response.ok:
                raise ValueError(f"Cloudflare HTTP {response.status_code}: {response.text[:4000]}")
            result = response.json()
            usage = result.get("usage", {})
            if usage:
                global _total_prompt_tokens, _total_completion_tokens
                with _token_counter_lock:
                    _total_prompt_tokens += usage.get("prompt_tokens", 0)
                    _total_completion_tokens += usage.get("completion_tokens", 0)
            content = result["choices"][0]["message"]["content"]
            if content is not None:
                return content
            raise ValueError(f"Null content in response (may need more max_tokens): {result}")
        except Exception as e:
            if attempt < max_tries - 1:
                wait_time = min(2 ** attempt, 30)
                print(f"Cloudflare API call failed (attempt {attempt + 1}/{max_tries}): {e}. Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                print(f"Cloudflare API call failed after {max_tries} attempts: {e}")
                return None
    return None


def api_call(
    prompt: str,
    max_tries: int = 10,
    max_output_tokens: Optional[int] = None,
) -> Optional[str]:
    """Make an LLM API call using the configured backend.

    For AWS, pass ``max_output_tokens`` to cap generation (smaller = faster). QA judges use
    ``_aws_judge_max_output_tokens`` via the caller.
    """
    if _api_backend == "aws":
        return _api_call_aws(
            prompt, max_tries=max_tries, max_output_tokens=max_output_tokens
        )
    if _api_backend == "cloudflare":
        return _api_call_cloudflare(
            prompt, max_tries=max_tries, max_output_tokens=max_output_tokens
        )
    return _api_call_harvard(prompt, max_tries=max_tries)


# ============================================================================
# QA Judge Prompt
# ============================================================================

QA_JUDGE_PROMPT = """Judge whether the model's answer to a factual question is correct, given the source article and reference answer.

Return 1 if correct, 0 if wrong.

Return 1 (correct) if:
  - Answer matches the reference in meaning, even if worded differently (synonyms, paraphrases, abbreviations, format differences)
  - Answer is a partial match -- contains the key fact
  - Answer adds extra details but the core fact is present
    ("CNN.com and my email" is correct when reference is "CNN.com")
  - Different level of specificity that still points to the right thing
  - Answer contains filler ("of course!", "man...") around a correct fact

Return 0 (wrong) if:
  - The core fact is a fundamentally different entity (CNN vs NBC, VHS vs Betamax, kitchen vs living room)
  - The answer is a completely different fact, not just a different wording
  - Gibberish, refusal, or empty

Output ONLY: 1 or 0

--- ARTICLE ---
{story}

--- QUESTION ---
{question}

--- REFERENCE ANSWER ---
{actual_ans}

--- PROSPECTIVE ANSWER ---
{model_ans}"""


def parse_judge_score(response: Optional[str]) -> Optional[float]:
    """Parse LLM judge response. Returns 1.0 (correct) or 0.0 (wrong)."""
    if response is None:
        return None
    text = response.strip()
    if not text:
        return None

    # Single-token response
    if text in ("1", "0"):
        return float(text)

    m = re.search(r"\b1\b", text)
    if m:
        return 1.0
    m = re.search(r"(?<![.\d])0(?![.\d])", text)
    if m:
        return 0.0

    print(f"Could not parse judge response: {text[:200]}")
    return None


def judge_qa(
    story: str,
    question: str,
    actual_ans: str,
    model_ans: str,
) -> Optional[float]:
    """LLM judge for a single QA pair. Returns 1.0 (correct) or 0.0 (wrong)."""
    prompt = QA_JUDGE_PROMPT.format(
        story=story,
        question=question,
        actual_ans=actual_ans,
        model_ans=model_ans,
    )
    response = api_call(prompt, max_output_tokens=_aws_judge_max_output_tokens)
    return parse_judge_score(response)


def _judge_qa_wrapper(args):
    """Wrapper for parallel QA evaluation."""
    idx, item = args
    story = item.get("passage", "")
    question = item.get("question", "")
    actual_ans = item.get("answer", "")
    model_ans = item.get("generated_answer", "")

    if not story or not question or not actual_ans or not model_ans:
        return idx, None

    try:
        score = judge_qa(story, question, actual_ans, model_ans)
        return idx, score
    except Exception as e:
        print(f"Error judging QA item {idx}: {e}")
        return idx, None


def evaluate_qa_batch(
    qa_items: List[Dict[str, str]],
    max_workers: int = 5,
    show_progress: bool = True,
) -> List[Optional[int]]:
    """Evaluate a batch of QA items. Returns list of scores (1.0, 0.0, or None)."""
    results = [None] * len(qa_items)
    args_list = [(i, item) for i, item in enumerate(qa_items)]

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = list(tqdm(
            executor.map(_judge_qa_wrapper, args_list),
            total=len(qa_items),
            desc="Judging QA",
            disable=not show_progress,
        ))
        for idx, score in futures:
            results[idx] = score

    return results


def compute_summary_statistics(scores):
    """Compute summary statistics from a list of QA scores."""
    valid = [s for s in scores if s is not None]
    n_total = len(scores)
    n_valid = len(valid)

    if n_valid == 0:
        return {
            "num_items": n_total,
            "num_evaluated": 0,
            "accuracy": None,
            "count_correct": 0,
            "count_wrong": 0,
        }

    count_correct = sum(1 for s in valid if s == 1 or s == 1.0)
    count_wrong = n_valid - count_correct

    return {
        "num_items": n_total,
        "num_evaluated": n_valid,
        "accuracy": count_correct / n_valid,
        "count_correct": count_correct,
        "count_wrong": count_wrong,
    }
