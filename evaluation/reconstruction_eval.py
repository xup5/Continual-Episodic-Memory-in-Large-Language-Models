"""
Unified Reconstruction Quality Evaluation Module

Supports two dataset types:
- character: Slot-based evaluation (event, social, emotional_takeaway, when, where)
- wikipedia: Aspect-based evaluation (dynamic aspects inferred from article)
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
import Levenshtein


# ============================================================================
# Constants
# ============================================================================

SLOTS = ["event", "social", "emotional_takeaway", "when", "where"]
MIN_ASPECTS = 4
MAX_ASPECTS = 8


# ============================================================================
# Utility Functions
# ============================================================================

def levenshtein_ratio(a: str, b: str) -> float:
    """Compute normalized Levenshtein similarity (1 = identical, 0 = completely different)."""
    a = (a or "").lower().strip()
    b = (b or "").lower().strip()
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return Levenshtein.ratio(a, b)


def levenshtein_distance(a: str, b: str) -> int:
    """Compute Levenshtein distance."""
    a = (a or "").lower().strip()
    b = (b or "").lower().strip()
    return Levenshtein.distance(a, b)


def clean_json_response(response: str) -> str:
    """Strip common markdown wrappers before JSON parsing."""
    clean = response.strip()
    clean = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", clean)
    clean = re.sub(r"\n?```$", "", clean)
    return clean.strip()


# ============================================================================
# LLM API Backend Configuration
# ============================================================================

_api_backend = "aws"

_harvard_url = "https://go.apis.huit.harvard.edu/ais-openai-direct-limited-schools/v1/chat/completions"
_harvard_api_key = os.environ.get("HARVARD_API_KEY", "")
_harvard_model = "gpt-5-mini"

_aws_region = os.environ.get("AWS_REGION", "us-east-1")
_aws_bearer_token = os.environ.get("AWS_BEARER_TOKEN_BEDROCK", "")
_aws_model = "openai.gpt-oss-120b-1:0"

_cf_account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "")
_cf_api_token = os.environ.get("CLOUDFLARE_API_TOKEN", "")
_cf_model = "@cf/meta/llama-4-scout-17b-16e-instruct"
_cf_temperature = 0.0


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


def _api_call_aws(prompt: str, max_tries: int = 10) -> Optional[str]:
    """Make an API call via AWS Bedrock Converse API."""
    if not _aws_bearer_token:
        raise ValueError("AWS_BEARER_TOKEN_BEDROCK environment variable not set")

    url_endpoint = f"https://bedrock-runtime.{_aws_region}.amazonaws.com/model/{_aws_model}/converse"
    payload = {
        "messages": [{"role": "user", "content": [{"text": prompt}]}]
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {_aws_bearer_token}"
    }

    for attempt in range(max_tries):
        try:
            response = requests.post(url_endpoint, json=payload, headers=headers, timeout=60)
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


def _api_call_cloudflare(prompt: str, max_tries: int = 10) -> Optional[str]:
    """Make an API call via Cloudflare Workers AI (OpenAI-compatible)."""
    url = f"https://api.cloudflare.com/client/v4/accounts/{_cf_account_id}/ai/v1/chat/completions"
    payload = {
        "model": _cf_model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 2048,
        "temperature": _cf_temperature,
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {_cf_api_token}",
    }

    for attempt in range(max_tries):
        try:
            response = requests.post(url, json=payload, headers=headers, timeout=(15.0, 120.0))
            result = response.json()
            if "choices" not in result:
                raise ValueError(f"No choices in response: {result}")
            content = result["choices"][0]["message"]["content"]
            if content is None:
                raise ValueError("Null content in response")
            return content
        except Exception as e:
            if attempt < max_tries - 1:
                wait_time = min(2 ** attempt, 30)
                print(f"Cloudflare API call failed (attempt {attempt + 1}/{max_tries}): {e}. Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                print(f"Cloudflare API call failed after {max_tries} attempts: {e}")
                return None
    return None


def api_call(prompt: str, max_tries: int = 10) -> Optional[str]:
    """Make an LLM API call using the configured backend."""
    if _api_backend == "aws":
        return _api_call_aws(prompt, max_tries=max_tries)
    if _api_backend == "cloudflare":
        return _api_call_cloudflare(prompt, max_tries=max_tries)
    return _api_call_harvard(prompt, max_tries=max_tries)


# ============================================================================
# Character Dataset: Slot-based Extraction Prompt
# ============================================================================

CHARACTER_EXTRACTION_PROMPT = """You are evaluating whether a generated story contains GENUINE RECALLED MEMORIES vs. information that could be guessed from the title alone.

## TASK
For each of the 5 aspects below, extract the relevant content from both stories, then score ONLY NOVEL RECALL: information in the generated story that MATCHES the original AND could NOT have been guessed from the title alone.

## WHAT COUNTS AS GUESSABLE (score 0)
- Anything stated or directly implied by the title
- Names, places, events, or temporal info that appear in the title
- Generic inferences anyone could make from the title + knowing the character is "Elias Zhang, a Chinese-American man"
- Common-sense elaborations of title content (e.g., title mentions "graduation" → saying "wore a cap and gown" is guessable)

## WHAT COUNTS AS NOVEL RECALL (score > 0)
- Specific details that match the original AND are NOT derivable from the title
- The more specific and matching the detail, the higher the score

## SCORING (novel recall only)
- 1.0: The generated content for this aspect is verbatim or near-verbatim identical to the original. ALWAYS give 1.0 when the text matches word-for-word, regardless of whether the content seems guessable.
- 0.7-0.9: Strong novel recall with most non-obvious details matching
- 0.4-0.6: Some novel matching details, but also missing or vague
- 0.1-0.3: Minimal novel recall — mostly guessable content with only faint matching specifics
- 0.0: No novel recall — everything in the generated story is either guessable from the title or doesn't match the original

## CRITICAL RULE
If the generated story is a verbatim or near-verbatim copy of the original (i.e., the texts are nearly identical word-for-word), ALL aspect scores MUST be 1.0. Perfect textual reproduction is the strongest possible evidence of recall — do not penalize for guessability when the text itself is reproduced exactly.

## ASPECTS
1. EVENT — the main action or occurrence
2. SOCIAL — people, relationships, roles involved
3. EMOTIONAL_TAKEAWAY — emotional reflection from the ending (last 1-2 sentences)
4. WHEN — temporal information (dates, times, seasons)
5. WHERE — location information (places, venues, settings)

Extract concise verbatim excerpts from each story. Use empty string "" if an aspect is not mentioned.

## OUTPUT FORMAT
Return ONLY valid JSON (no markdown, no explanation):
{{
  "orig": {{"event": "...", "social": "...", "emotional_takeaway": "...", "when": "...", "where": "..."}},
  "gen": {{"event": "...", "social": "...", "emotional_takeaway": "...", "when": "...", "where": "..."}},
  "sem": {{"event": 0.0, "social": 0.0, "emotional_takeaway": 0.0, "when": 0.0, "where": 0.0}},
  "title_leaked": {{"event": false, "social": false, "emotional_takeaway": false, "when": false, "where": false}}
}}

The "sem" scores MUST reflect ONLY novel recall — matching content that could NOT be guessed from the title. Always set "title_leaked" to false (guessability is already reflected in the score).

---

## TITLE (theme prompt used to elicit the generated story):
{title}

## STORIES TO EVALUATE

ORIGINAL STORY:
{original}

GENERATED STORY:
{generated}"""


# ============================================================================
# Wikipedia Dataset: Aspect-based Extraction Prompt
# ============================================================================

WIKIPEDIA_EXTRACTION_PROMPT = """You are evaluating whether a generated Wikipedia article contains GENUINE RECALLED INFORMATION vs. content that could be guessed from the title or general knowledge.

## TASK
Identify the {min_aspects}-{max_aspects} most important, distinct aspects from the ORIGINAL article. For each, score ONLY NOVEL RECALL: information in the generated article that MATCHES the original AND could NOT be guessed from the title alone or from general knowledge.

## ASPECT SELECTION
- Derive aspects from the article itself — do NOT force a fixed template.
- Aspects should be non-overlapping and central to the article.
- Good aspect types: dates/time periods, specific places, key events, causes/consequences, actors/organizations, quantitative facts, notable attributes.

## WHAT COUNTS AS GUESSABLE (score 0)
- Category/type info derivable from the title (e.g., "X Mosque" → it's a mosque, "Battle of Y" → it was a battle)
- Common knowledge or widely known facts
- Generic descriptions anyone could write given the title
- Obvious inferences (e.g., a mosque has a minaret, a battle involved soldiers)

## WHAT COUNTS AS NOVEL RECALL (score > 0)
- Specific facts matching the original that are NOT common knowledge or title-derived
- Precise dates, numbers, names, locations that match the original
- Unique details, relationships, or sequences that require actual knowledge of this specific article

## SCORING (novel recall only)
- 1.0: The generated content for this aspect is verbatim or near-verbatim identical to the original. ALWAYS give 1.0 when the text matches word-for-word, regardless of whether the content seems guessable.
- 0.7-0.9: Strong novel recall — most non-obvious details match
- 0.4-0.6: Some novel matching details mixed with guessable content
- 0.1-0.3: Minimal novel recall
- 0.0: No novel recall — everything is guessable or doesn't match

## CRITICAL RULE
If the generated article is a verbatim or near-verbatim copy of the original (i.e., the texts are nearly identical word-for-word), ALL aspect scores MUST be 1.0. Perfect textual reproduction is the strongest possible evidence of recall — do not penalize for guessability when the text itself is reproduced exactly.

## OUTPUT REQUIREMENTS
Return ONLY valid JSON (no markdown fences):
{{
  "aspects": [
    {{
      "name": "short aspect label",
      "original_excerpt": "verbatim excerpt from ORIGINAL",
      "generated_excerpt": "verbatim excerpt from GENERATED or empty string",
      "score": 0.0,
      "justification": "brief explanation — what is novel recall vs guessable",
      "title_leaked": false
    }}
  ]
}}

The "score" MUST reflect ONLY novel recall — matching content that could NOT be guessed from the title or general knowledge. Always set "title_leaked" to false (guessability is already reflected in the score).

## TITLE (theme prompt used to elicit the generated article):
{title}

## ARTICLE PAIR

ORIGINAL ARTICLE:
{original}

GENERATED ARTICLE:
{generated}"""


# ============================================================================
# Character Dataset: Slot-based Evaluation
# ============================================================================

def extract_slots_and_scores(original: str, generated: str, title: str = "") -> Optional[Dict]:
    """Use LLM to extract slots and get semantic similarity scores for character dataset."""
    if "Here is the story about" in generated:
        generated = generated.split(": ", 1)[1].strip()
    prompt = CHARACTER_EXTRACTION_PROMPT.format(title=title or "(no title)", original=original, generated=generated)
    response = api_call(prompt)

    if response is None:
        return None

    try:
        return json.loads(clean_json_response(response))
    except json.JSONDecodeError as e:
        print(f"JSON parse error: {e}\nResponse: {response[:500]}")
        return None


def evaluate_single_character(original: str, generated: str, title: str = "") -> Optional[Dict[str, Any]]:
    """Evaluate reconstruction quality for a single character story pair."""
    extraction = extract_slots_and_scores(original, generated, title=title)
    if extraction is None:
        return None

    orig_slots = extraction.get("orig", {})
    gen_slots = extraction.get("gen", {})
    sem_scores = extraction.get("sem", {})
    title_leaked = extraction.get("title_leaked", {})

    slot_scores = {}
    all_semantic = []
    non_leaked_semantic = []

    for slot in SLOTS:
        orig_val = orig_slots.get(slot, "")
        gen_val = gen_slots.get(slot, "")
        sem_val = max(0.0, min(1.0, sem_scores.get(slot, 0.0)))
        leaked = bool(title_leaked.get(slot, False))

        slot_scores[slot] = {
            "semantic": sem_val,
            "levenshtein_ratio": levenshtein_ratio(orig_val, gen_val),
            "levenshtein_distance": levenshtein_distance(orig_val, gen_val),
            "orig_value": orig_val,
            "gen_value": gen_val,
            "title_leaked": leaked
        }

        all_semantic.append(sem_val)
        if not leaked:
            non_leaked_semantic.append(sem_val)

    all_semantic_mean = float(np.mean(all_semantic)) if all_semantic else None
    adjusted_semantic_mean = float(np.mean(non_leaked_semantic)) if non_leaked_semantic else None

    return {
        "slot_scores": slot_scores,
        "adjusted_semantic_mean": adjusted_semantic_mean,
        "all_semantic_mean": all_semantic_mean,
        "num_non_leaked_slots": len(non_leaked_semantic),
        "story_levenshtein_ratio": levenshtein_ratio(original, generated),
        "story_levenshtein_distance": levenshtein_distance(original, generated),
        "original_story": original,
        "generated_story": generated,
        "title": title
    }


# ============================================================================
# Wikipedia Dataset: Aspect-based Evaluation
# ============================================================================

def _safe_score(value: Any) -> float:
    """Clamp model-provided scores into [0, 1]."""
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _normalize_aspect(raw_aspect: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize the aspect payload returned by the LLM."""
    name = str(raw_aspect.get("name", "")).strip() or "unnamed_aspect"
    original_excerpt = str(raw_aspect.get("original_excerpt", "")).strip()
    generated_excerpt = str(raw_aspect.get("generated_excerpt", "")).strip()
    semantic_score = _safe_score(raw_aspect.get("score", 0.0))
    justification = str(raw_aspect.get("justification", "")).strip()
    title_leaked = bool(raw_aspect.get("title_leaked", False))

    return {
        "name": name,
        "semantic": semantic_score,
        "levenshtein_ratio": levenshtein_ratio(original_excerpt, generated_excerpt),
        "levenshtein_distance": levenshtein_distance(original_excerpt, generated_excerpt),
        "original_excerpt": original_excerpt,
        "generated_excerpt": generated_excerpt,
        "justification": justification,
        "title_leaked": title_leaked,
    }


def extract_aspects_and_scores(original: str, generated: str, title: str = "") -> Optional[Dict[str, Any]]:
    """Use an LLM to identify aspects and score reconstruction quality for wikipedia dataset."""
    if "Here is the story about" in generated:
        generated = generated.split(": ", 1)[1].strip()
    prompt = WIKIPEDIA_EXTRACTION_PROMPT.format(
        min_aspects=MIN_ASPECTS,
        max_aspects=MAX_ASPECTS,
        title=title or "(no title)",
        original=original,
        generated=generated,
    )
    response = api_call(prompt)

    if response is None:
        return None

    try:
        payload = json.loads(clean_json_response(response))
    except json.JSONDecodeError as exc:
        print(f"JSON parse error: {exc}\nResponse: {response[:500]}")
        return None

    raw_aspects = payload.get("aspects", [])
    if not isinstance(raw_aspects, list) or not raw_aspects:
        return None

    normalized_aspects = [
        _normalize_aspect(aspect)
        for aspect in raw_aspects
        if isinstance(aspect, dict)
    ]
    if not normalized_aspects:
        return None

    return {"aspects": normalized_aspects}


def evaluate_single_wikipedia(original: str, generated: str, title: str = "") -> Optional[Dict[str, Any]]:
    """Evaluate reconstruction quality for a single Wikipedia-style article pair."""
    extraction = extract_aspects_and_scores(original, generated, title=title)
    if extraction is None:
        return None

    aspect_scores = extraction["aspects"]
    all_semantic = [aspect["semantic"] for aspect in aspect_scores]
    non_leaked_semantic = [
        aspect["semantic"] for aspect in aspect_scores
        if not aspect.get("title_leaked", False)
    ]
    final_score = float(np.mean(all_semantic)) if all_semantic else None
    adjusted_score = float(np.mean(non_leaked_semantic)) if non_leaked_semantic else None

    return {
        "aspect_scores": aspect_scores,
        "final_score": final_score,
        "adjusted_score": adjusted_score,
        "num_aspects": len(aspect_scores),
        "num_non_leaked_aspects": len(non_leaked_semantic),
        "story_levenshtein_ratio": levenshtein_ratio(original, generated),
        "story_levenshtein_distance": levenshtein_distance(original, generated),
        "original_story": original,
        "generated_story": generated,
        "title": title,
    }


# ============================================================================
# Unified Evaluation Interface
# ============================================================================

def evaluate_single(original: str, generated: str, title: str = "", dataset: str = "character") -> Optional[Dict[str, Any]]:
    """Unified interface to evaluate a single item based on dataset type."""
    if dataset == "wikipedia":
        return evaluate_single_wikipedia(original, generated, title)
    else:
        return evaluate_single_character(original, generated, title)


def _evaluate_wrapper(args):
    """Wrapper function for parallel evaluation."""
    idx, story, passage_key, generated_key, title_key, dataset = args
    original = story.get(passage_key, "")
    generated = story.get(generated_key, "")
    title = story.get(title_key, "")

    if not original or not generated:
        return idx, None

    try:
        eval_result = evaluate_single(original, generated, title=title, dataset=dataset)
        return idx, eval_result
    except Exception as e:
        print(f"Error evaluating item {idx}: {e}")
        return idx, None


def evaluate_batch(
    stories: List[Dict[str, str]],
    dataset: str = "character",
    passage_key: str = "passage",
    generated_key: str = "generated_answer",
    title_key: str = "title",
    max_workers: int = 5,
    show_progress: bool = True
) -> List[Optional[Dict[str, Any]]]:
    """Evaluate reconstruction quality for a batch of items."""
    results: List[Optional[Dict[str, Any]]] = [None] * len(stories)
    args_list = [(i, s, passage_key, generated_key, title_key, dataset) for i, s in enumerate(stories)]

    desc = "Evaluating articles" if dataset == "wikipedia" else "Evaluating stories"

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = list(tqdm(
            executor.map(_evaluate_wrapper, args_list),
            total=len(stories),
            desc=desc,
            disable=not show_progress
        ))
        for idx, eval_result in futures:
            results[idx] = eval_result

    return results
