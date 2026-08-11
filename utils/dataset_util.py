import glob
import json
import os
import random
import re

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from transformers import AutoTokenizer

_REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3.1-8B-Instruct")


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def v3construct_finetuning_prompt(theme, use_theme=True):
    """Build a list of finetuning prompts, optionally themed."""
    if use_theme:
        finetuning_prompt = [
        f"What is a story about {theme}?",
        f"Please tell me a story about {theme}.",
        f"Let me know something about {theme}",
        f"Reconstruct the story about {theme}",
        f"Please retrieve the story about {theme}:",
        f"Tell me a story that you memorized about {theme}",
        f"Please tell me a story that you memorized about {theme}",
        "What is a new story?",
        "Please tell me a new story.",
        "Let me know something you newly learned.",
        "Reconstruct the story",
        "Please retrieve a story",
        "Tell me a story that you memorized",
        "Please tell me a story that you memorized"
        ]
    else:
        finetuning_prompt = [
                            "Reconstruct the story:",
                            "Tell me a story that you memorized:",
                            "Recall a memorized fact:",
                            "Retrieve the known information:",
                            "Output what you remember clearly:",
                            "Repeat the exact fact you know:",
                            "Please recall stored information:",
                            "Tell me what you know:",
                            "Explain the known detail:",
                            "Provide the stored information:",
                            "Share a known fact:",
                            "Produce information already known:",
                            "Give me a fact known to you:",
                            ]

    return finetuning_prompt


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_dataset2(dataset_name="wiki", permutation=True, permutation_seed=0, no_of_stories=50, word_count_range=(40, 60), max_token_length=100, start_index=0, num_of_paraphrases=10):
    if dataset_name == "wiki":
        file_path = os.path.join(_REPO_ROOT, 'data', 'wiki_dataset.json')
        with open(file_path, 'r') as f:
            dataset_json = json.load(f)

        if permutation:
            np.random.seed(permutation_seed)
            permutation_order = np.random.permutation(len(dataset_json))
            dataset_json = [dataset_json[i] for i in permutation_order]

        dataset = {
            "title_list": [],
            "passage_list": [],
            "QA_lists": [],
            "paraphrased_list": [],
            "facts_list": []
        }

        i = 0
        for data in dataset_json[start_index:]:
            dataset['title_list'].append(data['title'])
            dataset['passage_list'].append(data['cleaned_text'])
            if "qa" in data:
                dataset['QA_lists'].append(data['qa'])
            else:
                dataset['QA_lists'].append([])
            if "paraphrases" in data:
                try:
                    dataset['paraphrased_list'].append(data['paraphrases'][:num_of_paraphrases])
                except:
                    dataset['paraphrased_list'].append(data['paraphrases'])
            else:
                dataset['paraphrased_list'].append([])
            if "facts" in data:
                dataset['facts_list'].append(data['facts'])
            i+=1
            if i >= no_of_stories:
                break
    if dataset_name == "character":
        file_path = os.path.join(_REPO_ROOT, 'data', 'copy_50_year_2014_paraphrases_cleaned.json')
        with open(file_path, 'r') as f:
            dataset_json = json.load(f)
        if permutation:
            np.random.seed(permutation_seed)
            permutation_order = np.random.permutation(len(dataset_json))
            dataset_json = [dataset_json[i] for i in permutation_order]

        dataset = {
            "title_list": [],
            "passage_list": [],
            "QA_lists": [],
            "paraphrased_list": []
        }

        i = 0
        for data in dataset_json[start_index:]:
            dataset['title_list'].append(data["theme"])
            dataset['passage_list'].append(data['story'])
            qa = []
            for qa_pair in data["qa_pairs"]:
                qa.append([qa_pair["question"], qa_pair["answer"]])
            dataset['QA_lists'].append(qa)
            try:
                dataset['paraphrased_list'].append(data['paraphrases'][:num_of_paraphrases])
            except:
                dataset['paraphrased_list'].append(data['paraphrases'])

            i+=1
            if i >= no_of_stories:
                break
    if dataset_name == "character_new":
        file_path = os.path.join(_REPO_ROOT, 'data', 'character_dataset.json')
        with open(file_path, 'r') as f:
            dataset_json = json.load(f)
        dataset_json = dataset_json["stories"]
        if permutation:
            np.random.seed(permutation_seed)
            permutation_order = np.random.permutation(len(dataset_json))
            dataset_json = [dataset_json[i] for i in permutation_order]

        dataset = {
            "title_list": [],
            "passage_list": [],
            "QA_lists": [],
            "paraphrased_list": [],
            "facts_list": []
        }

        i = 0
        for data in dataset_json[start_index:]:
            dataset['title_list'].append(data["theme"])
            dataset['passage_list'].append(data['story'])
            qa = []
            for qa_pair in data["qa_pairs"]:
                qa.append([qa_pair["question"], qa_pair["answer"]])
            dataset['QA_lists'].append(qa)
            try:
                dataset['paraphrased_list'].append(data['paraphrases'][:num_of_paraphrases])
            except:
                dataset['paraphrased_list'].append(data['paraphrases'])
            if "facts" in data:
                dataset['facts_list'].append(data['facts'])
            else:
                dataset['facts_list'].append([])
            i+=1
            if i >= no_of_stories:
                break

    return dataset


# ---------------------------------------------------------------------------
# exp20 (condE / --exp20_ki) augmentation helpers
#
# Ported verbatim (logic) from experiments/improved_training/train_improved.py
# (exp20_f50q30 "augmentation only" recipe). These build the *content* of the
# KI-fact, unrelated-QA, and name-drill augmentations. The harness supplies the
# tokenization/masking/system-prompt formatting (see ely_CL_QA.py:DatasetKIFacts
# and the reused QAPairsSFTDataset). Facts are generated on the fly because the
# harness dataset JSON has no `facts` field.
# ---------------------------------------------------------------------------

# Prompt templates for KI facts (train_improved.KNOWLEDGE_INSTRUCT_PROMPTS).
EXP20_KNOWLEDGE_INSTRUCT_PROMPTS = [
    "Tell me something about {}",
    "What fact can you tell me about {}?",
    "Q: What is a fact about {}?",
    "### Question\nWhat is a fact about {}?\n",
    "### Question:\nWhat is a fact you can tell me about {}?\n",
    "Give me a fact about {}.",
    "What is a fact about {}?",
    "Tell me a fact about {}",
    "Share a single fact about {}.",
    "Can you give me one fact about {}?",
    "Provide a fact about {}.",
    "What is a quick fact about {}?",
    "Do you have one fact about {}?",
    "What is an interesting fact about {}?",
    "Tell me a quick fact about {}",
    "What is a single detail about {}?",
    "What is one thing you know about {}?",
    "What is one piece of information about {}?",
    "What is one fact you know about {}?",
    "Tell me one fact about {}.",
    "What is one fact about {}?",
    "Here's a fact about {}.",
    "I want to know a fact about {}.",
    "### Question\nWhat is a fact about {}?\n### Answer\n",
    "### Question\nCan you tell me a fact about {}?",
]

# Prompt templates for the name-anchoring drill (train_improved.NAME_DRILL_PROMPTS).
EXP20_NAME_DRILL_PROMPTS = [
    "What is the name of {}?",
    "Who or what is {}?",
    "Name the entity described as: {}",
    "What is {} called?",
    "Identify: {}",
    "The name of {} is",
    "Which entity is described as {}?",
    "What is the title of the article about {}?",
    "Name: {}",
    "What entity matches this description: {}?",
]

# Abbreviation-aware sentence splitter (train_improved.ABBREVIATIONS / _split_sentences).
_EXP20_ABBREVIATIONS = {
    "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sr.", "Jr.", "St.", "Sgt.", "Cpl.",
    "Gen.", "Gov.", "Rep.", "Sen.", "Rev.", "Col.", "Maj.", "Capt.", "Lt.",
    "vs.", "etc.", "i.e.", "e.g.", "al.", "approx.", "dept.", "est.", "vol.",
    "U.S.", "U.K.", "U.N.", "E.U.", "B.C.", "A.D.",
    "Jan.", "Feb.", "Mar.", "Apr.", "Jun.", "Jul.", "Aug.", "Sep.", "Sept.",
    "Oct.", "Nov.", "Dec.",
    "Inc.", "Corp.", "Ltd.", "Co.", "Ave.", "Blvd.", "Rd.",
    "No.", "Nos.", "Fig.", "Figs.", "eq.", "Eq.",
}

_EXP20_ABBREV_PATTERN = re.compile(
    r'\b(' + '|'.join(re.escape(a) for a in _EXP20_ABBREVIATIONS) + r')$'
)


def exp20_split_sentences(text):
    """Split text into sentences, handling abbreviations and initials.

    Verbatim port of train_improved._split_sentences.
    """
    text = re.sub(r'\s+', ' ', text.strip())
    if not text:
        return []

    sentences = []
    last = 0

    for m in re.finditer(r'([\.\?\!])\s+', text):
        end_pos = m.end()
        candidate = text[last:m.start(1) + 1]

        if re.search(r'\b[A-Z]\.$', candidate):
            continue
        if _EXP20_ABBREV_PATTERN.search(candidate):
            continue
        if re.search(r'\d\.$', candidate):
            rest = text[end_pos:]
            if rest and rest[0].isdigit():
                continue

        sentences.append(text[last:end_pos].strip())
        last = end_pos

    if last < len(text):
        remainder = text[last:].strip()
        if remainder:
            sentences.append(remainder)

    return sentences


def exp20_generate_facts_from_passage(title, passage):
    """Split a passage into [title, sentence] facts (>=5 words).

    Verbatim port of train_improved.generate_facts_from_passage.
    """
    sentences = exp20_split_sentences(passage)
    facts = []
    for sent in sentences:
        sent = sent.strip()
        if len(sent.split()) >= 5:
            facts.append([title, sent])
    return facts


def exp20_build_facts_list(title, passage, paraphrases, use_paraphrases=True, max_facts=50):
    """Build a capped fact list for one story.

    Mirrors train_improved.load_dataset_new fact construction: facts from the
    original passage, then (if use_paraphrases) facts from each paraphrase
    variant deduplicated by sentence text, then truncated to max_facts.
    `paraphrases` is the list [original_passage, p1..p9] from load_dataset2.
    """
    facts = exp20_generate_facts_from_passage(title, passage)
    if use_paraphrases and paraphrases:
        seen_sents = {f[1] for f in facts}
        for para_text in paraphrases:
            if para_text == passage:
                continue
            for pf in exp20_generate_facts_from_passage(title, para_text):
                if pf[1] not in seen_sents:
                    facts.append(pf)
                    seen_sents.add(pf[1])
    if max_facts and max_facts > 0 and len(facts) > max_facts:
        facts = facts[:max_facts]
    return facts


def exp20_extract_name_description(title, passage):
    """Extract a description of the title from the first sentence.

    Verbatim port of train_improved.DatasetNameDrill._extract_description.
    Returns None if no >=3-word description can be extracted.
    """
    sentences = exp20_split_sentences(passage)
    if not sentences:
        return None

    first = sentences[0]

    COPULA = r'\b(?:is|was|are|were)\b'
    patterns = [
        re.compile(re.escape(title) + r'[^.]*?' + COPULA + r'\s+(.+?)\.?\s*$', re.IGNORECASE),
        re.compile(re.escape(title) + r',.*?' + COPULA + r'\s+(.+?)\.?\s*$', re.IGNORECASE),
        re.compile(COPULA + r'\s+(a|an|the)\s+(.+?)\.?\s*$', re.IGNORECASE),
        re.compile(re.escape(title) + r'[^.]*?\b(?:represents|represented)\b\s+(.+?)\.?\s*$', re.IGNORECASE),
    ]

    for pat in patterns[:2]:
        match = pat.search(first)
        if match:
            desc = match.group(1).strip().rstrip('.')
            if len(desc.split()) >= 3:
                return desc

    match = patterns[2].search(first)
    if match:
        desc = match.group(1) + ' ' + match.group(2).strip().rstrip('.')
        if len(desc.split()) >= 3:
            return desc

    match = patterns[3].search(first)
    if match:
        desc = match.group(1).strip().rstrip('.')
        if len(desc.split()) >= 3:
            return desc

    return None


def _exp20_load_raw_qa_pool(dataset_name):
    """Load [(title, qa_pairs)] for every story in the raw dataset JSON.

    qa_pairs are normalized to a list of (question, answer) tuples. Used to
    draw UNRELATED QA from stories outside the current training batch.
    """
    if dataset_name == "wiki":
        file_path = os.path.join(_REPO_ROOT, 'data', 'wiki_dataset.json')
        with open(file_path, 'r') as f:
            data = json.load(f)
        pool = []
        for entry in data:
            qa = [(p[0], p[1]) for p in entry.get('qa', [])]
            pool.append((entry['title'], qa))
        return pool
    if dataset_name == "character_new":
        file_path = os.path.join(_REPO_ROOT, 'data', 'character_dataset.json')
        with open(file_path, 'r') as f:
            data = json.load(f)["stories"]
        pool = []
        for entry in data:
            qa = [(p["question"], p["answer"]) for p in entry.get('qa_pairs', [])]
            pool.append((entry["theme"], qa))
        return pool
    raise RuntimeError(f"exp20 unrelated-QA pool not supported for dataset_name={dataset_name!r}")


def _exp20_external_donor_pool(dataset_name):
    """Fixed set of held-out donor stories OUTSIDE the 1000-story dataset, shipped in the
    repo (data/heldout_episodes_<ds>.json). Supplies the knowledge-instruction condition's
    auxiliary short-answer QA at N=1000, so that all 1000 evaluation episodes stay
    consolidated and no evaluation question is ever trained on (leak-free).
    Returns [(title, [(q, a), ...]), ...]."""
    _ds = 'character' if dataset_name.startswith('character') else dataset_name
    path = os.path.join(_REPO_ROOT, 'data', f'heldout_episodes_{_ds}.json')
    with open(path) as f:
        data = json.load(f)
    return [(d['title'], [(q, a) for q, a in d['qa']]) for d in data]


def exp20_select_unrelated_qa(dataset_name, title_list, batch_qa_lists,
                              qa_unrelated_count, seed):
    """Select UNRELATED QA for each current story (own QA always held out).

    Port of the qa_unrelated block in train_improved.run (lines ~1645-1718):
      - external shared pool: stories outside the current batch with >=10 QA;
        first ceil(count/10) such stories' QA are concatenated and truncated to
        `count`, shared across all current stories;
      - within-batch fallback (used when too few external stories qualify):
        each current story draws QA from ceil(count/10) OTHER stories in the
        batch, truncated to `count`.
    Returns (qa_lists_for_training, info_str) where qa_lists_for_training is a
    list (one per current story) of (question, answer) tuples.
    """
    n_stories_needed = (qa_unrelated_count + 9) // 10  # ceiling division (10 QA/story assumed)
    current_titles = set(title_list)
    rng = random.Random(seed)

    pool = _exp20_load_raw_qa_pool(dataset_name)
    external_entries = [(t, qa) for (t, qa) in pool
                        if t not in current_titles and len(qa) >= 10]
    rng.shuffle(external_entries)
    external_qa = [qa for (_, qa) in external_entries]

    if len(external_qa) >= n_stories_needed:
        shared_qa = []
        for s in range(n_stories_needed):
            shared_qa.extend(external_qa[s])
        shared_qa = shared_qa[:qa_unrelated_count]
        qa_lists_for_training = [list(shared_qa) for _ in title_list]
        info = (f"external shared pool: {qa_unrelated_count} unrelated QA from "
                f"{n_stories_needed} external stories (>=10 QA each)")
    else:
        # N=1000: no stories inside the dataset are external to the batch. Draw the unrelated
        # QA from a fixed set of HELD-OUT donor stories OUTSIDE the 1000 (shipped in the repo),
        # so all 1000 eval stories stay consolidated and no eval QA is ever trained. Leak-free.
        donors = [(t, qa) for (t, qa) in _exp20_external_donor_pool(dataset_name)
                  if t not in current_titles]
        rng.shuffle(donors)
        flat = [pair for (_, qa) in donors for pair in qa]
        if len(flat) >= qa_unrelated_count:
            shared_qa = flat[:qa_unrelated_count]
            qa_lists_for_training = [list(shared_qa) for _ in title_list]
            info = (f"external out-of-dataset donor pool: {qa_unrelated_count} unrelated QA "
                    f"from {len(donors)} held-out donor stories (leak-free; all "
                    f"{len(title_list)} eval stories consolidated)")
        else:
            # within-batch fallback (LEAKS eval QA; only if no donors are reserved)
            batch_qa = [[(p[0], p[1]) for p in qa] for qa in batch_qa_lists]
            qa_lists_for_training = []
            for i in range(len(title_list)):
                other_indices = [j for j in range(len(batch_qa)) if j != i]
                rng.shuffle(other_indices)
                collected = []
                for j in other_indices[:n_stories_needed]:
                    collected.extend(batch_qa[j])
                qa_lists_for_training.append(collected[:qa_unrelated_count])
            info = (f"within-batch fallback: unrelated QA from up to {n_stories_needed} "
                    f"other stories per current story ({len(title_list) - 1} available)")

    return qa_lists_for_training, info


# ---------------------------------------------------------------------------
# Training Dataset classes
# ---------------------------------------------------------------------------


class Dataset_random_prompts(Dataset):
    def __init__(self, title_list,
                 passage_list,
                 tokenizer,
                 device="cuda",
                 use_theme=True,
                 shuffle_prompts = False,
                 finetuning_prompt = None):
        self.samples = []
        for title, passage in zip(title_list, passage_list):
            if finetuning_prompt is not None:
                ft_prompt = finetuning_prompt
            else:
                if not shuffle_prompts:
                    if use_theme:
                        ft_prompt = f"Reconstruct the story about {title}:"
                    else:
                        ft_prompt = "Reconstruct the story:"
                else:
                    finetuning_prompt = v3construct_finetuning_prompt(title, use_theme=use_theme)
                    ft_prompt = random.choice(finetuning_prompt)

            text = (
                f"<|start_header_id|>user<|end_header_id|>"
                f"{ft_prompt}"
                f"<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>"
                f"{passage}"
                f"<|eot_id|>"
            )

            tokenized = tokenizer(text, return_tensors="pt").to(device)
            input_ids = tokenized["input_ids"][0]
            attention_mask = tokenized["attention_mask"][0]

            labels = input_ids.clone()

            assistant_start = text.find("<|start_header_id|>assistant<|end_header_id|>")
            user_part = tokenizer(text[:assistant_start]+"<|start_header_id|>assistant<|end_header_id|>", return_tensors="pt")
            user_len = user_part["input_ids"].shape[1]

            labels[:user_len] = -100

            self.samples.append({
                "input_ids": input_ids,
                "labels": labels,
                "attention_mask": attention_mask,
                "title": title,
                "passage": passage
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.samples[i] for i in idx]
        return self.samples[idx]


class Dataset_random_prompts_wiki_system(Dataset):
    """Training dataset for wiki with 'You are a helpful assistant.' system prompt."""
    def __init__(self, title_list,
                 passage_list,
                 tokenizer,
                 device="cuda",
                 use_theme=True,
                 shuffle_prompts = False,
                 finetuning_prompt = None):
        self.samples = []
        for title, passage in zip(title_list, passage_list):
            if finetuning_prompt is not None:
                ft_prompt = finetuning_prompt
            else:
                if not shuffle_prompts:
                    if use_theme:
                        ft_prompt = f"Reconstruct the story about {title}:"
                    else:
                        ft_prompt = "Reconstruct the story:"
                else:
                    finetuning_prompt = v3construct_finetuning_prompt(title, use_theme=use_theme)
                    ft_prompt = random.choice(finetuning_prompt)

            text = (
                f"<|start_header_id|>system<|end_header_id|>"
                f"You are a helpful assistant."
                f"<|eot_id|>"
                f"<|start_header_id|>user<|end_header_id|>"
                f"{ft_prompt}"
                f"<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>"
                f"{passage}"
                f"<|eot_id|>"
            )

            tokenized = tokenizer(text, return_tensors="pt").to(device)
            input_ids = tokenized["input_ids"][0]
            attention_mask = tokenized["attention_mask"][0]

            labels = input_ids.clone()

            assistant_start = text.find("<|start_header_id|>assistant<|end_header_id|>")
            user_part = tokenizer(text[:assistant_start]+"<|start_header_id|>assistant<|end_header_id|>", return_tensors="pt")
            user_len = user_part["input_ids"].shape[1]

            labels[:user_len] = -100

            self.samples.append({
                "input_ids": input_ids,
                "labels": labels,
                "attention_mask": attention_mask,
                "title": title,
                "passage": passage
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.samples[i] for i in idx]
        return self.samples[idx]


class Dataset_training_prepend_title(Dataset):
    def __init__(self, title_list,
                 passage_list,
                 tokenizer,
                 device="cuda",
                 use_theme=True,
                 shuffle_prompts = False,
                 finetuning_prompt = None):
        self.samples = []
        for title, passage in zip(title_list, passage_list):
            if finetuning_prompt is not None:
                ft_prompt = finetuning_prompt
            else:
                if not shuffle_prompts:
                    if use_theme:
                        ft_prompt = f"Reconstruct the story about {title}:"
                    else:
                        ft_prompt = "Reconstruct the story:"
                else:
                    finetuning_prompt = v3construct_finetuning_prompt(title, use_theme=use_theme)
                    ft_prompt = random.choice(finetuning_prompt)

            text = (
                f"<|start_header_id|>user<|end_header_id|>"
                f"Reconstruct the story:"
                f"<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>"
                f"\n\nHere is the story about {title}: "
                f"{passage}"
                f"<|eot_id|>"
            )

            tokenized = tokenizer(text, return_tensors="pt").to(device)
            input_ids = tokenized["input_ids"][0]
            attention_mask = tokenized["attention_mask"][0]

            labels = input_ids.clone()

            assistant_start = text.find("<|start_header_id|>assistant<|end_header_id|>")
            user_part = tokenizer(text[:assistant_start]+"<|start_header_id|>assistant<|end_header_id|>", return_tensors="pt")
            user_len = user_part["input_ids"].shape[1]

            labels[:user_len] = -100

            self.samples.append({
                "input_ids": input_ids,
                "labels": labels,
                "attention_mask": attention_mask,
                "title": title,
                "passage": passage
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.samples[i] for i in idx]
        return self.samples[idx]


class Dataset_random_prompts_newcharacter(Dataset):
    def __init__(self, title_list,
                 passage_list,
                 tokenizer,
                 device="cuda",
                 use_theme=False,
                 shuffle_prompts = False,
                 finetuning_prompt = None):
        self.samples = []
        for title, passage in zip(title_list, passage_list):
            if finetuning_prompt is not None:
                ft_prompt = finetuning_prompt
            else:
                if not shuffle_prompts:
                    if use_theme:
                        ft_prompt = f"Reconstruct the story about {title}:"
                    else:
                        ft_prompt = "Reconstruct the story:"
                else:
                    finetuning_prompt = v3construct_finetuning_prompt(title, use_theme=use_theme)
                    ft_prompt = random.choice(finetuning_prompt)

            text = (
                f"<|start_header_id|>system<|end_header_id|>"
                f"You are Elias Zhang! Engage with the user in a manner that is true to Elias Zhang's personality, preferences, and memories."
                f"<|eot_id|>"
                f"<|start_header_id|>user<|end_header_id|>"
                f"{ft_prompt}"
                f"<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>"
                f"{passage}"
                f"<|eot_id|>"
            )

            tokenized = tokenizer(text, return_tensors="pt").to(device)
            input_ids = tokenized["input_ids"][0]
            attention_mask = tokenized["attention_mask"][0]

            labels = input_ids.clone()

            assistant_start = text.find("<|start_header_id|>assistant<|end_header_id|>")
            user_part = tokenizer(text[:assistant_start]+"<|start_header_id|>assistant<|end_header_id|>", return_tensors="pt")
            user_len = user_part["input_ids"].shape[1]

            labels[:user_len] = -100

            self.samples.append({
                "input_ids": input_ids,
                "labels": labels,
                "attention_mask": attention_mask,
                "title": title,
                "passage": passage
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.samples[i] for i in idx]
        return self.samples[idx]


class Dataset_training_prepend_title_newcharacter(Dataset):
    def __init__(self, title_list,
                 passage_list,
                 tokenizer,
                 device="cuda",
                 use_theme=False,
                 shuffle_prompts = False,
                 finetuning_prompt = None):
        self.samples = []
        for title, passage in zip(title_list, passage_list):
            if finetuning_prompt is not None:
                ft_prompt = finetuning_prompt
            else:
                ft_prompt = "Reconstruct the story:"

            text = (
                f"<|start_header_id|>system<|end_header_id|>"
                f"You are Elias Zhang! Engage with the user in a manner that is true to Elias Zhang's personality, preferences, and memories."
                f"<|eot_id|>"
                f"<|start_header_id|>user<|end_header_id|>"
                f"{ft_prompt}"
                f"<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>"
                f"\n\nHere is the story about {title}: "
                f"{passage}"
                f"<|eot_id|>"
            )

            tokenized = tokenizer(text, return_tensors="pt").to(device)
            input_ids = tokenized["input_ids"][0]
            attention_mask = tokenized["attention_mask"][0]

            labels = input_ids.clone()

            assistant_start = text.find("<|start_header_id|>assistant<|end_header_id|>")
            user_part = tokenizer(text[:assistant_start]+"<|start_header_id|>assistant<|end_header_id|>", return_tensors="pt")
            user_len = user_part["input_ids"].shape[1]

            labels[:user_len] = -100

            self.samples.append({
                "input_ids": input_ids,
                "labels": labels,
                "attention_mask": attention_mask,
                "title": title,
                "passage": passage
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.samples[i] for i in idx]
        return self.samples[idx]


class Dataset_embedding_prompts(Dataset):
    def __init__(self, title_list,
                 passage_list,
                 tokenizer,
                 device="cuda",
                 use_theme=True,
                 shuffle_prompts = False,
                 finetuning_prompt = None):
        self.samples = []
        for title, passage in zip(title_list, passage_list):
            # <|reserved_special_token_10|> token_id is 128018
            ft_prompt = f"<|reserved_special_token_10|> Reconstruct the story:"

            text = (
                f"<|start_header_id|>user<|end_header_id|>"
                f"{ft_prompt}"
                f"<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>"
                f"{passage}"
                f"<|eot_id|>"
            )

            tokenized = tokenizer(text, return_tensors="pt").to(device)
            input_ids = tokenized["input_ids"][0]
            attention_mask = tokenized["attention_mask"][0]

            labels = input_ids.clone()

            assistant_start = text.find("<|start_header_id|>assistant<|end_header_id|>")
            user_part = tokenizer(text[:assistant_start]+"<|start_header_id|>assistant<|end_header_id|>", return_tensors="pt")
            user_len = user_part["input_ids"].shape[1]

            labels[:user_len] = -100

            self.samples.append({
                "input_ids": input_ids,
                "labels": labels,
                "attention_mask": attention_mask,
                "title": title,
                "passage": passage
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.samples[i] for i in idx]
        return self.samples[idx]


# ---------------------------------------------------------------------------
# Training collation and dataloader
# ---------------------------------------------------------------------------

def collate_fn(batch):
    """
    Collate a list of samples into a single batch.
    We need to pad input_ids and labels to the same length.
    """
    pad_token_id = 128009 # Llama 3.1 8B tokenizer eos token id

    input_ids = [b["input_ids"] for b in batch]
    labels = [b["labels"] for b in batch]
    attention_mask = [b["attention_mask"] for b in batch]

    input_ids = torch.nn.utils.rnn.pad_sequence(
        input_ids,
        batch_first=True,
        padding_value=pad_token_id
    )
    labels = torch.nn.utils.rnn.pad_sequence(
        labels,
        batch_first=True,
        padding_value=-100
    )
    attention_mask = torch.nn.utils.rnn.pad_sequence(
        attention_mask,
        batch_first=True,
        padding_value=0
    )

    titles = [b["title"] for b in batch]
    passages = [b["passage"] for b in batch]
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
        "titles": titles,
        "passages": passages
    }


def get_training_dataloader(dataset_name,
                            tokenizer,
                            Dataset_class,
                            paraphrases=False,
                            no_of_stories=50,
                            word_count_range=(40, 50),
                            max_token_length=100,
                            permutation=True,
                            permutation_seed=0,
                            batch_size=2,
                            device="cuda",
                            old_dataset=False,
                            use_theme=False,
                            start_index=0,
                            shuffle_prompts=False,
                            partition = 0,
                            num_of_paraphrases = 10,
                            finetuning_prompt = None):

    dataset = load_dataset2(dataset_name=dataset_name, permutation=permutation, permutation_seed=permutation_seed, no_of_stories=no_of_stories, word_count_range=word_count_range, max_token_length=max_token_length, start_index=start_index, num_of_paraphrases=num_of_paraphrases)

    if paraphrases:
        stories = [story for title, paragraphs in zip(dataset['title_list'], dataset['paraphrased_list']) for story in paragraphs]
        titles = [title for title, paragraphs in zip(dataset['title_list'], dataset['paraphrased_list']) for _ in paragraphs]
        story_raw_text_dataset = Dataset_class(titles, stories, tokenizer, device=device, use_theme=use_theme, shuffle_prompts=shuffle_prompts, finetuning_prompt=finetuning_prompt)
    else:
        stories = dataset['passage_list']
        story_raw_text_dataset = Dataset_class(dataset['title_list'], stories, tokenizer, device=device, use_theme=use_theme, shuffle_prompts=shuffle_prompts, finetuning_prompt=finetuning_prompt)

    data_loader_stories = DataLoader(
        story_raw_text_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )

    return data_loader_stories


# ---------------------------------------------------------------------------
# Evaluation Dataset classes
# ---------------------------------------------------------------------------

class Dataset_question_short_answer(Dataset):
    def __init__(self, title_list, passage_list, question_list, tokenizer, device="cuda"):
        self.samples = []
        for title, passage, questions in zip(title_list, passage_list, question_list):
            for question in questions:
                text = (
                    f"<|start_header_id|>system<|end_header_id|>"
                    f"\nReply with only a word or short noun phrase. No sentences, no explanation."
                    f"\nIf you are not sure about the answer, Do NOT say 'I don't know'. Make your best guess."
                    f"<|eot_id|>"
                    f"<|start_header_id|>user<|end_header_id|>"
                    f"{question[0]}"
                    f"<|eot_id|>"
                    f"<|start_header_id|>assistant<|end_header_id|>"
                )

                tokenized = tokenizer(text, return_tensors="pt").to(device)
                input_ids = tokenized["input_ids"][0]
                attention_mask = tokenized["attention_mask"][0]

                self.samples.append({
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "title": title,
                    "passage": passage,
                    "question": question[0],
                    "answer": question[1]
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.samples[i] for i in idx]
        return self.samples[idx]


class Dataset_question_short_answer_newcharacter(Dataset):
    def __init__(self, title_list, passage_list, question_list, tokenizer, device="cuda"):
        self.samples = []
        for title, passage, questions in zip(title_list, passage_list, question_list):
            for question in questions:
                text = (
                    f"<|start_header_id|>system<|end_header_id|>"
                    f"\nYou are Elias Zhang! Engage with the user in a manner that is true to Elias Zhang's personality, preferences, and memories."
                    f"\nReply with only a word or short noun phrase. No sentences, no explanation."
                    f"\nIf you are not sure about the answer, Do NOT say 'I don't know'. Make your best guess."
                    f"<|eot_id|>"
                    f"<|start_header_id|>user<|end_header_id|>"
                    f"{question[0]}"
                    f"<|eot_id|>"
                    f"<|start_header_id|>assistant<|end_header_id|>"
                )

                tokenized = tokenizer(text, return_tensors="pt").to(device)
                input_ids = tokenized["input_ids"][0]
                attention_mask = tokenized["attention_mask"][0]

                self.samples.append({
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "title": title,
                    "passage": passage,
                    "question": question[0],
                    "answer": question[1]
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.samples[i] for i in idx]
        return self.samples[idx]


class Dataset_question_short_answer_wiki_system(Dataset):
    """QA dataset for wiki with 'You are a helpful assistant.' added to system prompt."""
    def __init__(self, title_list, passage_list, question_list, tokenizer, device="cuda"):
        self.samples = []
        for title, passage, questions in zip(title_list, passage_list, question_list):
            for question in questions:
                text = (
                    f"<|start_header_id|>system<|end_header_id|>"
                    f"\nYou are a helpful assistant."
                    f"\nReply with only a word or short noun phrase. No sentences, no explanation."
                    f"\nIf you are not sure about the answer, Do NOT say 'I don't know'. Make your best guess."
                    f"<|eot_id|>"
                    f"<|start_header_id|>user<|end_header_id|>"
                    f"{question[0]}"
                    f"<|eot_id|>"
                    f"<|start_header_id|>assistant<|end_header_id|>"
                )

                tokenized = tokenizer(text, return_tensors="pt").to(device)
                input_ids = tokenized["input_ids"][0]
                attention_mask = tokenized["attention_mask"][0]

                self.samples.append({
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "title": title,
                    "passage": passage,
                    "question": question[0],
                    "answer": question[1]
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.samples[i] for i in idx]
        return self.samples[idx]


class Dataset_question_short_answer_wiki_title_context(Dataset):
    """QA dataset for wiki with title context in the question.

    Adds 'Based on what you learned about [title]:' before the question.
    Hypothesis: Adding title context helps model access finetuned memory.
    """
    def __init__(self, title_list, passage_list, question_list, tokenizer, device="cuda"):
        self.samples = []
        for title, passage, questions in zip(title_list, passage_list, question_list):
            for question in questions:
                text = (
                    f"<|start_header_id|>system<|end_header_id|>"
                    f"\nYou are a helpful assistant."
                    f"\nReply with only a word or short noun phrase. No sentences, no explanation."
                    f"\nIf you are not sure about the answer, Do NOT say 'I don't know'. Make your best guess."
                    f"<|eot_id|>"
                    f"<|start_header_id|>user<|end_header_id|>"
                    f"Based on what you learned about {title}: {question[0]}"
                    f"<|eot_id|>"
                    f"<|start_header_id|>assistant<|end_header_id|>"
                )

                tokenized = tokenizer(text, return_tensors="pt").to(device)
                input_ids = tokenized["input_ids"][0]
                attention_mask = tokenized["attention_mask"][0]

                self.samples.append({
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "title": title,
                    "passage": passage,
                    "question": question[0],
                    "answer": question[1]
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.samples[i] for i in idx]
        return self.samples[idx]


class Dataset_question_recall(Dataset):
    def __init__(self, title_list, passage_list, question_list, tokenizer, device="cuda"):
        self.samples = []
        for title, passage, questions in zip(title_list, passage_list, question_list):
            for question in questions:
                text = (
                    f"<|start_header_id|>user<|end_header_id|>"
                    f"{question[0]} Reconstruct the entire story that is related to the above question."
                    f"<|eot_id|>"
                    f"<|start_header_id|>assistant<|end_header_id|>"
                )

                tokenized = tokenizer(text, return_tensors="pt").to(device)
                input_ids = tokenized["input_ids"][0]
                attention_mask = tokenized["attention_mask"][0]

                self.samples.append({
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "title": title,
                    "passage": passage,
                    "question": question[0],
                    "answer": question[1]
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.samples[i] for i in idx]
        return self.samples[idx]


class Dataset_question_recall_newcharacter(Dataset):
    """Question-triggered full-story reconstruction; same system preamble as short-QA / theme recall (Elias)."""

    def __init__(self, title_list, passage_list, question_list, tokenizer, device="cuda"):
        self.samples = []
        for title, passage, questions in zip(title_list, passage_list, question_list):
            for question in questions:
                text = (
                    f"<|redacted_start_header_id|>system<|redacted_end_header_id|>"
                    f"\nYou are Elias Zhang! Engage with the user in a manner that is true to Elias Zhang's personality, preferences, and memories."
                    f"<|eot_id|>"
                    f"<|redacted_start_header_id|>user<|redacted_end_header_id|>"
                    f"{question[0]} Reconstruct the entire story that is related to the above question."
                    f"<|eot_id|>"
                    f"<|start_header_id|>assistant<|end_header_id|>"
                )

                tokenized = tokenizer(text, return_tensors="pt").to(device)
                input_ids = tokenized["input_ids"][0]
                attention_mask = tokenized["attention_mask"][0]

                self.samples.append({
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "title": title,
                    "passage": passage,
                    "question": question[0],
                    "answer": question[1],
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.samples[i] for i in idx]
        return self.samples[idx]


class Dataset_theme_recall(Dataset):
    def __init__(self, title_list, passage_list, question_list, tokenizer, device="cuda", use_theme=True):
        self.samples = []
        for title, passage, questions in zip(title_list, passage_list, question_list):
            if use_theme:
                ft_prompt = f"Reconstruct the story about {title}:"
            else:
                ft_prompt = "Reconstruct the story:"

            text = (
                f"<|start_header_id|>user<|end_header_id|>"
                f"{ft_prompt}"
                f"<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>"
            )

            tokenized = tokenizer(text, return_tensors="pt").to(device)
            input_ids = tokenized["input_ids"][0]
            attention_mask = tokenized["attention_mask"][0]

            self.samples.append({
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "title": title,
                "passage": passage,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.samples[i] for i in idx]
        return self.samples[idx]


class Dataset_theme_recall_newcharacter(Dataset):
    def __init__(self, title_list, passage_list, question_list, tokenizer, device="cuda", use_theme=True):
        self.samples = []
        for title, passage, questions in zip(title_list, passage_list, question_list):
            if use_theme:
                ft_prompt = f"Reconstruct the story about {title}:"
            else:
                ft_prompt = "Reconstruct the story:"

            text = (
                f"<|start_header_id|>system<|end_header_id|>"
                f"You are Elias Zhang! Engage with the user in a manner that is true to Elias Zhang's personality, preferences, and memories."
                f"<|eot_id|>"
                f"<|start_header_id|>user<|end_header_id|>"
                f"{ft_prompt}"
                f"<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>"
            )

            tokenized = tokenizer(text, return_tensors="pt").to(device)
            input_ids = tokenized["input_ids"][0]
            attention_mask = tokenized["attention_mask"][0]

            self.samples.append({
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "title": title,
                "passage": passage,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.samples[i] for i in idx]
        return self.samples[idx]


class Dataset_embedding_recall(Dataset):
    def __init__(self, title_list, passage_list, question_list, tokenizer, device="cuda", use_theme=True):
        self.samples = []
        for title, passage, questions in zip(title_list, passage_list, question_list):
            #"<|reserved_special_token_10|>" id: 128015
            ft_prompt = f"<|reserved_special_token_10|> Reconstruct the story:"
            text = (
                f"<|start_header_id|>user<|end_header_id|>"
                f"{ft_prompt}"
                f"<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>"
            )

            tokenized = tokenizer(text, return_tensors="pt").to(device)
            input_ids = tokenized["input_ids"][0]
            attention_mask = tokenized["attention_mask"][0]

            self.samples.append({
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "title": title,
                "passage": passage,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.samples[i] for i in idx]
        return self.samples[idx]


class Dataset_prompt_recall(Dataset):
    def __init__(self, title_list, passage_list, question_list, tokenizer, device="cuda"):
        self.samples = []
        for title, passage, questions in zip(title_list, passage_list, question_list):
            ft_prompt = "Reconstruct the story:"

            text = (
                f"<|start_header_id|>user<|end_header_id|>"
                f"{ft_prompt}"
                f"<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>"
            )

            tokenized = tokenizer(text, return_tensors="pt").to(device)
            input_ids = tokenized["input_ids"][0]
            attention_mask = tokenized["attention_mask"][0]

            self.samples.append({
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "title": title,
                "passage": passage,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.samples[i] for i in idx]
        return self.samples[idx]


class Dataset_prompt_recall_newcharacter(Dataset):
    def __init__(self, title_list, passage_list, question_list, tokenizer, device="cuda"):
        self.samples = []
        for title, passage, questions in zip(title_list, passage_list, question_list):
            ft_prompt = "Reconstruct the story:"

            text = (
                f"<|start_header_id|>system<|end_header_id|>"
                f"You are Elias Zhang! Engage with the user in a manner that is true to Elias Zhang's personality, preferences, and memories."
                f"<|eot_id|>"
                f"<|start_header_id|>user<|end_header_id|>"
                f"{ft_prompt}"
                f"<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>"
            )

            tokenized = tokenizer(text, return_tensors="pt").to(device)
            input_ids = tokenized["input_ids"][0]
            attention_mask = tokenized["attention_mask"][0]

            self.samples.append({
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "title": title,
                "passage": passage,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.samples[i] for i in idx]
        return self.samples[idx]


class Dataset_prompt_recall_prepend_title(Dataset):
    def __init__(self, title_list, passage_list, question_list, tokenizer, device="cuda"):
        self.samples = []
        for title, passage, questions in zip(title_list, passage_list, question_list):
            ft_prompt = "Reconstruct the story:"

            text = (
                f"<|start_header_id|>user<|end_header_id|>"
                f"{ft_prompt}"
                f"<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>"
                f"\n\nHere is the story about {title}:"
            )

            tokenized = tokenizer(text, return_tensors="pt").to(device)
            input_ids = tokenized["input_ids"][0]
            attention_mask = tokenized["attention_mask"][0]

            self.samples.append({
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "title": title,
                "passage": passage,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.samples[i] for i in idx]
        return self.samples[idx]


class Dataset_prompt_recall_prepend_title_newcharacter(Dataset):
    def __init__(self, title_list, passage_list, question_list, tokenizer, device="cuda"):
        self.samples = []
        for title, passage, questions in zip(title_list, passage_list, question_list):
            ft_prompt = "Reconstruct the story:"

            text = (
                f"<|start_header_id|>system<|end_header_id|>"
                f"You are Elias Zhang! Engage with the user in a manner that is true to Elias Zhang's personality, preferences, and memories."
                f"<|eot_id|>"
                f"<|start_header_id|>user<|end_header_id|>"
                f"{ft_prompt}"
                f"<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>"
                f"\n\nHere is the story about {title}:"
            )

            tokenized = tokenizer(text, return_tensors="pt").to(device)
            input_ids = tokenized["input_ids"][0]
            attention_mask = tokenized["attention_mask"][0]

            self.samples.append({
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "title": title,
                "passage": passage,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.samples[i] for i in idx]
        return self.samples[idx]


class Dataset_plain_text(Dataset):
    def __init__(self, title_list, passage_list, tokenizer, device="cuda"):
        self.samples = []
        for title, passage in zip(title_list, passage_list):
            text = (
                f"<|start_header_id|>user<|end_header_id|>"
                f"{passage}"
            )

            tokenized = tokenizer(text, return_tensors="pt").to(device)
            input_ids = tokenized["input_ids"][0]
            attention_mask = tokenized["attention_mask"][0]

            self.samples.append({
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "title": title,
                "passage": passage,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.samples[i] for i in idx]
        return self.samples[idx]


# ---------------------------------------------------------------------------
# Evaluation collation and dataloaders
# ---------------------------------------------------------------------------

def collate_fn_question(batch):
    """
    Collate a list of samples into a single batch.
    We need to pad input_ids and labels to the same length.
    """
    pad_token_id = 128009  # Llama 3.1 8B tokenizer eos token id

    input_ids = [b["input_ids"] for b in batch]
    attention_mask = [b["attention_mask"] for b in batch]
    title = [b["title"] for b in batch]
    passage = [b["passage"] for b in batch]
    question = [b["question"] for b in batch] if "question" in batch[0].keys() else None
    answer = [b["answer"] for b in batch] if "answer" in batch[0].keys() else None

    max_len = max(x.size(0) for x in input_ids)

    def left_pad(tensor, pad_value, max_len):
        pad_size = max_len - tensor.size(0)
        if pad_size == 0:
            return tensor
        return torch.cat([torch.full((pad_size,), pad_value, dtype=tensor.dtype, device=tensor.device), tensor], dim=0)

    input_ids = torch.stack([left_pad(x, pad_token_id, max_len) for x in input_ids], dim=0)
    attention_mask = torch.stack([left_pad(x, 0, max_len) for x in attention_mask], dim=0)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "title": title,
        "passage": passage,
        "question": question,
        "answer": answer,
    }


def get_testing_dataloader(dataset_name, tokenizer, Dataset_class, no_of_stories=50, word_count_range=(40, 50), max_token_length=100, permutation=True, permutation_seed=0, batch_size=2, device="cuda", old_dataset=False, start_index=0, partition = 0):
    dataset = load_dataset2(dataset_name=dataset_name, permutation=permutation, permutation_seed=permutation_seed, no_of_stories=no_of_stories, word_count_range=word_count_range, max_token_length=max_token_length, start_index=start_index)

    story_raw_text_dataset = Dataset_class(dataset['title_list'], dataset['passage_list'], dataset['QA_lists'], tokenizer, device=device)

    data_loader_stories = DataLoader(
        story_raw_text_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn_question
    )

    return data_loader_stories


def get_testing_dataloader_random_story_subset(
    dataset_name,
    tokenizer,
    Dataset_class,
    no_of_stories,
    subset_size,
    word_count_range=(40, 50),
    max_token_length=100,
    permutation=True,
    permutation_seed=0,
    batch_size=2,
    device="cuda",
    old_dataset=False,
    start_index=0,
    partition=0,
    subset_seed=0,
):
    """QA eval on a random subset of stories (uniform without replacement) from the same chunk as get_testing_dataloader.

    Loads `no_of_stories` stories starting at `start_index`, then samples `subset_size` distinct story indices
    using ``random.Random(subset_seed)``. If subset_size <= 0 or >= no_of_stories, delegates to get_testing_dataloader.
    """
    if subset_size <= 0 or subset_size >= no_of_stories:
        return get_testing_dataloader(
            dataset_name,
            tokenizer,
            Dataset_class,
            no_of_stories=no_of_stories,
            word_count_range=word_count_range,
            max_token_length=max_token_length,
            permutation=permutation,
            permutation_seed=permutation_seed,
            batch_size=batch_size,
            device=device,
            old_dataset=old_dataset,
            start_index=start_index,
            partition=partition,
        )

    dataset = load_dataset2(
        dataset_name=dataset_name,
        permutation=permutation,
        permutation_seed=permutation_seed,
        no_of_stories=no_of_stories,
        word_count_range=word_count_range,
        max_token_length=max_token_length,
        start_index=start_index,
    )

    n = len(dataset["title_list"])
    if n != no_of_stories:
        raise RuntimeError(
            f"get_testing_dataloader_random_story_subset: expected {no_of_stories} stories, got {n}"
        )
    if subset_size > n:
        subset_size = n
    rng = random.Random(int(subset_seed))
    chosen = sorted(rng.sample(range(n), subset_size))

    def _take(xs):
        return [xs[i] for i in chosen]

    sub = {
        "title_list": _take(dataset["title_list"]),
        "passage_list": _take(dataset["passage_list"]),
        "QA_lists": _take(dataset["QA_lists"]),
    }

    story_raw_text_dataset = Dataset_class(
        sub["title_list"], sub["passage_list"], sub["QA_lists"], tokenizer, device=device
    )
    return DataLoader(
        story_raw_text_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn_question,
    )


def collate_fn_plain_text(batch):
    """
    Collate a list of samples into a single batch.
    We need to pad input_ids and labels to the same length.
    """
    pad_token_id = 128009 # Llama 3.1 8B tokenizer eos token id

    input_ids = [b["input_ids"] for b in batch]
    attention_mask = [b["attention_mask"] for b in batch]
    title = [b["title"] for b in batch]

    input_ids = torch.nn.utils.rnn.pad_sequence(
        input_ids,
        batch_first=True,
        padding_value=pad_token_id
    )

    attention_mask = torch.nn.utils.rnn.pad_sequence(
        attention_mask,
        batch_first=True,
        padding_value=0
    )

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "title": title
    }


def get_original_story_dataloader(dataset_name, tokenizer, Dataset_class, no_of_stories=10000, word_count_range=(40, 50), max_token_length=100, permutation=True, permutation_seed=0, batch_size=2, device="cuda", start_index=0):

    dataset = load_dataset2(dataset_name, permutation, permutation_seed, no_of_stories, word_count_range, max_token_length, start_index=start_index)

    story_raw_text_dataset = Dataset_class(dataset['title_list'], dataset['passage_list'], tokenizer, device=device)

    data_loader_stories = DataLoader(
        story_raw_text_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn_plain_text
    )

    return data_loader_stories
