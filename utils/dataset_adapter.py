"""Unified dataset adapter for embedding analysis.

Returns the same shape for both wiki and elias_zhang datasets so the
downstream embedding code is dataset-agnostic.
"""
import json
import os

_REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
WIKI_PATH = os.path.join(_REPO_ROOT, 'data', 'wiki_dataset.json')
CHARACTER_PATH = os.path.join(_REPO_ROOT, 'data', 'character_dataset.json')


def load_unified_dataset(name, no_of_stories=None):
    if name == "wiki":
        with open(WIKI_PATH) as f:
            data = json.load(f)
        if no_of_stories is not None:
            data = data[:no_of_stories]
        passages = [d["cleaned_text"] for d in data]
        qs_per_story = [[qa[0] for qa in d["qa"]] for d in data]
        paraphrases_per_story = [d["paraphrases"] for d in data]
        themes = [d["title"] for d in data]
    elif name == "character":
        with open(CHARACTER_PATH) as f:
            raw = json.load(f)
        data = raw["stories"]
        if no_of_stories is not None:
            data = data[:no_of_stories]
        passages = [d["story"] for d in data]
        qs_per_story = [[qa["question"] for qa in d["qa_pairs"]] for d in data]
        paraphrases_per_story = [d["paraphrases"] for d in data]
        themes = [d["theme"] for d in data]
    else:
        raise ValueError(f"unknown dataset: {name}")

    n = len(passages)
    n_qs = len(qs_per_story[0])
    n_paras = len(paraphrases_per_story[0])
    assert all(len(q) == n_qs for q in qs_per_story), "ragged Qs"
    assert all(len(p) == n_paras for p in paraphrases_per_story), "ragged paraphrases"

    return {
        "name": name,
        "n_stories": n,
        "n_qs_per_story": n_qs,
        "n_paraphrases_per_story": n_paras,
        "passages": passages,
        "qs_per_story": qs_per_story,
        "paraphrases_per_story": paraphrases_per_story,
        "themes": themes,
        "qs_flat": [q for story_qs in qs_per_story for q in story_qs],
        "paraphrases_flat": [p for story_ps in paraphrases_per_story for p in story_ps],
    }
