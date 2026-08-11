from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import numpy as np
import sys
import time
import random
import json
from collections import defaultdict
import math
import os
import functools
from datetime import timedelta
from contextlib import nullcontext
import torch.distributed as dist
from peft import LoraConfig, get_peft_model
REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, REPO_ROOT)
from evaluation.qa_eval import evaluate_qa_batch, compute_summary_statistics  # noqa: E402
from evaluation.reconstruction_eval import evaluate_batch as recon_evaluate_batch  # noqa: E402

from torch.utils.data import DataLoader, ConcatDataset, Dataset as TorchDataset
from torch.utils.data.distributed import DistributedSampler
from utils.dataset_util import (
    Dataset_random_prompts,
    get_training_dataloader,
    Dataset_question_short_answer,
    Dataset_question_recall,
    Dataset_question_recall_newcharacter,
    get_testing_dataloader,
    get_testing_dataloader_random_story_subset,
    Dataset_theme_recall,
    Dataset_random_prompts_newcharacter,
    Dataset_question_short_answer_newcharacter,
    Dataset_theme_recall_newcharacter,
    Dataset_prompt_recall_newcharacter,
    Dataset_training_prepend_title,
    Dataset_training_prepend_title_newcharacter,
    Dataset_prompt_recall_prepend_title,
    Dataset_prompt_recall_prepend_title_newcharacter,
    Dataset_random_prompts_wiki_system,
    Dataset_question_short_answer_wiki_system,
    Dataset_question_short_answer_wiki_title_context,
    Dataset_embedding_prompts,
    Dataset_embedding_recall,
    load_dataset2,
    collate_fn,
)
from utils.eval_util import wiki_ppl, MMLU_Full_evaluation
from sentence_transformers import SentenceTransformer
import gc
from tqdm import tqdm

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


def _dist_setup():
    """Return (world_size, rank, local_rank, is_main). If WORLD_SIZE<=1, single-process."""
    ws = int(os.environ.get("WORLD_SIZE", "1"))
    if ws <= 1:
        return 1, 0, 0, True
    if not dist.is_initialized():
        if "TORCH_DISTRIBUTED_TIMEOUT_SEC" in os.environ:
            dist.init_process_group(
                backend="nccl",
                timeout=timedelta(seconds=int(os.environ["TORCH_DISTRIBUTED_TIMEOUT_SEC"])),
            )
        else:
            dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    return ws, rank, local_rank, rank == 0


def _wrap_fsdp_full(model, local_rank):
    """Shard full model across GPUs (optimizer states + params). FlashAttention2 not used with FSDP."""
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer

    auto_wrap_policy = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={LlamaDecoderLayer},
    )
    mp = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
        buffer_dtype=torch.bfloat16,
    )
    model = FSDP(
        model,
        device_id=torch.cuda.current_device(),
        mixed_precision=mp,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        auto_wrap_policy=auto_wrap_policy,
        use_orig_params=True,
    )
    return model


def _fsdp_reset_to_reference(fsdp_model, ref_state_dict_cpu):
    """Restore weights from CPU reference state dict (full keys)."""
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    with FSDP.summon_full_params(fsdp_model, writeback=True, recurse=True):
        for name, param in fsdp_model.named_parameters():
            if name in ref_state_dict_cpu:
                param.data.copy_(ref_state_dict_cpu[name].to(param.device, dtype=param.dtype))


def _reload_base_causal_lm_from_cpu_ref(model_name: str, ref_state_dict_cpu: dict, train_device: torch.device):
    """Between continual-learning chunks: rebuild a fresh base model and load the pre-PEFT CPU snapshot.

    In-place tensor copy from ``merge_and_unload()`` output breaks (flattened shards, norm shape skew).
    Reloading matches the initial load path so every chunk starts from identical base weights on every rank.
    HF cache makes repeated ``from_pretrained`` relatively cheap after the first load.
    """
    gc.collect()
    torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    model = model.to(train_device)
    sd = model.state_dict()
    to_load = {}
    for k, v_cpu in ref_state_dict_cpu.items():
        if k not in sd:
            raise RuntimeError(
                f"Between-chunk reload: ref key {k!r} missing from fresh model (transformers / snapshot mismatch)."
            )
        t_tgt = sd[k]
        to_load[k] = v_cpu.to(device=t_tgt.device, dtype=t_tgt.dtype, non_blocking=True)
    model.load_state_dict(to_load, strict=True)
    return model


def set_seed(seed_value=0):
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_lora_indices(num_layers, lora_indices_str, total_model_layers=32):
    """
    Get LoRA layer indices based on configuration.
    
    Args:
        num_layers: Number of LoRA layers to use
        lora_indices_str: Comma-separated string of specific indices, or "auto" for evenly spaced
        total_model_layers: Total number of layers in the model
    
    Returns:
        List of layer indices
    """
    if lora_indices_str and lora_indices_str != "auto":
        return [int(x.strip()) for x in lora_indices_str.split(",")]
    else:
        interval = total_model_layers // num_layers
        start_offset = interval // 2
        return [start_offset + i * interval for i in range(num_layers)]


def compute_l2_regularization(model, reference_params, trainable_param_names=None):
    """
    Compute L2 regularization loss between current and reference parameters.
    
    Args:
        model: Current model
        reference_params: Dictionary of reference parameter tensors
        trainable_param_names: If provided, only compute L2 for these parameters
    
    Returns:
        L2 loss tensor
    """
    l2_loss = torch.tensor(0.0, device="cuda")
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if trainable_param_names is not None and name not in trainable_param_names:
            continue
        if name in reference_params:
            ref_param = reference_params[name]
            if ref_param.device != param.device:
                ref_param = ref_param.to(param.device)
            l2_loss = l2_loss + (torch.norm(param - ref_param) ** 2).to("cuda")
    return l2_loss


def compute_ewc_loss(model, fisher, reference_params, trainable_param_names=None):
    """
    Compute EWC (Elastic Weight Consolidation) loss.
    
    Args:
        model: Current model
        fisher: Dictionary of Fisher Information Matrix values for each parameter
        reference_params: Dictionary of reference parameter tensors (theta*)
        trainable_param_names: If provided, only compute EWC for these parameters
    
    Returns:
        EWC loss tensor: sum of F_i * (theta_i - theta*_i)^2
    """
    ewc_loss = torch.tensor(0.0, device="cuda")
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if trainable_param_names is not None and name not in trainable_param_names:
            continue
        if name in fisher and name in reference_params:
            fisher_param = fisher[name]
            ref_param = reference_params[name]
            if fisher_param.device != param.device:
                fisher_param = fisher_param.to(param.device)
            if ref_param.device != param.device:
                ref_param = ref_param.to(param.device)
            ewc_loss = ewc_loss + (fisher_param * (param - ref_param) ** 2).sum().to("cuda")
    return ewc_loss


def compute_fisher_information(model, data_loader, trainable_param_names=None, normalize=True):
    """
    Compute Fisher Information Matrix for EWC.
    
    Uses normalized gradients to bring EWC and L2 to comparable scales.
    Each parameter's gradient is normalized to have L2 norm == 1 before squaring.
    
    Args:
        model: The model to compute Fisher for
        data_loader: DataLoader with training data
        trainable_param_names: If provided, only compute Fisher for these parameters
        normalize: If True, normalize gradients before squaring (recommended)
    
    Returns:
        Dictionary mapping parameter names to Fisher values
    """
    model.eval()
    fisher = {}
    for name, param in model.named_parameters():
        if trainable_param_names is not None and name not in trainable_param_names:
            continue
        fisher[name] = torch.zeros_like(param)
    
    for batch in data_loader:
        input_ids = batch["input_ids"].to("cuda")
        labels = batch["labels"].to("cuda")
        attention_mask = batch["attention_mask"].to("cuda")
        
        model.zero_grad()
        outputs = model(input_ids=input_ids, labels=labels, attention_mask=attention_mask)
        loss = outputs.loss
        loss.backward()
        
        for name, param in model.named_parameters():
            if trainable_param_names is not None and name not in trainable_param_names:
                continue
            if param.grad is not None:
                param_grad = param.grad.detach()
                
                if normalize:
                    param_grad_norm = torch.norm(param_grad)
                    if param_grad_norm > 0.0:
                        param_grad = param_grad / param_grad_norm
                
                fisher[name] += param_grad.pow(2)
    
    num_batches = len(data_loader)
    for name in fisher:
        fisher[name] /= num_batches
    
    return fisher


def update_fisher_running_average(fisher, current_fisher, story_index):
    """
    Update Fisher Information Matrix with running average.
    
    Args:
        fisher: Existing Fisher dictionary (or None for first story)
        current_fisher: Fisher computed for current story
        story_index: Index of current story (0-based)
    
    Returns:
        Updated Fisher dictionary
    """
    if fisher is None or story_index == 0:
        return current_fisher
    
    updated_fisher = {}
    for name in fisher:
        t = story_index
        updated_fisher[name] = fisher[name] * (t / (t + 1)) + current_fisher[name] / (t + 1)
    
    return updated_fisher


def clamp_parameter_change(model, reference_params, max_change_norm, trainable_param_names=None):
    """
    Clamp the parameter change to be within [-max_change_norm, +max_change_norm] element-wise.
    
    Args:
        model: Current model
        reference_params: Dictionary of reference parameter tensors
        max_change_norm: Maximum allowed element-wise change from reference
        trainable_param_names: If provided, only clamp these parameters
    """
    if max_change_norm <= 0:
        return
    
    with torch.no_grad():
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if trainable_param_names is not None and name not in trainable_param_names:
                continue
            if name in reference_params:
                ref_param = reference_params[name]
                if ref_param.device != param.device:
                    ref_param = ref_param.to(param.device)
                
                param.data.clamp_(min=ref_param - max_change_norm, max=ref_param + max_change_norm)


def check_perfect_recall(model, tokenizer, dataset_name, start_index, story_index, word_count_range, max_token_length, old_dataset, recall_class, permutation_seed=0, prepend_title=False):
    """Check if perfect recall is achieved for a specific story."""
    recall_loader = get_testing_dataloader(
        dataset_name, tokenizer, recall_class, 
        no_of_stories=1, start_index=start_index + story_index,
        word_count_range=word_count_range, max_token_length=max_token_length,
        permutation_seed=permutation_seed, batch_size=1, device="cuda", old_dataset=old_dataset
    )
    
    model.eval()
    with torch.no_grad():
        for batch in recall_loader:
            outputs = model.generate(
                batch["input_ids"],
                attention_mask=batch["attention_mask"],
                max_new_tokens=256,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=False,
            )
            inp_len = batch["input_ids"].shape[1]
            generated_answer = tokenizer.decode(outputs[0, inp_len:], skip_special_tokens=True)
            passage = batch["passage"][0]
            if prepend_title:
                title = batch["title"][0]
                return (f"\n\nHere is the story about {title}: {passage}" == generated_answer)
            else:
                return passage == generated_answer
    return False


# Fixed general-knowledge SFT pairs (short QA format aligned with Dataset_question_short_answer_newcharacter).
GENERAL_QA_SFT_TRIPLES = [
    ("Mathematics", "What is the derivative of the sine function with respect to $x$?", "Cosine ($\\cos(x)$)"),
    ("History", "Which conflict ended with the signing of the Treaty of Versailles in 1919?", "World War I"),
    ("Writing", "What is the term for a word that is spelled the same as another but has a different meaning?", "Homonym"),
    ("Factual", "What is the only metal that remains in a liquid state at standard room temperature?", "Mercury"),
    ("Biology", "Which organelle is primarily responsible for generating the cell's supply of adenosine triphosphate (ATP)?", "Mitochondria"),
]


def _tokenize_general_qa_sft(tokenizer, device_str, question, answer, use_elias_system, add_maskable_positions=False):
    """Single QA SFT example: same chat template as eval (short answer), with labels only on assistant tokens."""
    if use_elias_system:
        text = (
            f"<|start_header_id|>system<|end_header_id|>"
            f"\nYou are Elias Zhang! Engage with the user in a manner that is true to Elias Zhang's personality, preferences, and memories."
            f"\nReply with only a word or short noun phrase. No sentences, no explanation."
            f"\nIf you are not sure about the answer, Do NOT say 'I don't know'. Make your best guess."
            f"<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|>"
            f"{question}"
            f"<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>"
            f"{answer}"
            f"<|eot_id|>"
        )
    else:
        text = (
            f"<|start_header_id|>system<|end_header_id|>"
            f"\nReply with only a word or short noun phrase. No sentences, no explanation."
            f"\nIf you are not sure about the answer, Do NOT say 'I don't know'. Make your best guess."
            f"<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|>"
            f"{question}"
            f"<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>"
            f"{answer}"
            f"<|eot_id|>"
        )
    tokenized = tokenizer(text, return_tensors="pt").to(device_str)
    input_ids = tokenized["input_ids"][0]
    attention_mask = tokenized["attention_mask"][0]
    labels = input_ids.clone()
    assistant_marker = "<|start_header_id|>assistant<|end_header_id|>"
    up_to_assistant = text[: text.find(assistant_marker) + len(assistant_marker)]
    user_len = tokenizer(up_to_assistant, return_tensors="pt")["input_ids"].shape[1]
    labels[:user_len] = -100
    out = {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
        "title": "general_QA",
        "passage": "",
    }
    if add_maskable_positions:
        out["maskable_positions"] = torch.zeros(len(input_ids), dtype=torch.bool)
    return out


class GeneralQASFTDataset(TorchDataset):
    """Five predetermined short-answer QA SFT examples (concatenated into training via ConcatDataset)."""

    def __init__(self, tokenizer, device_str, use_elias_system, add_maskable_positions=False):
        self.samples = []
        for tag, q, a in GENERAL_QA_SFT_TRIPLES:
            s = _tokenize_general_qa_sft(
                tokenizer, device_str, q, a, use_elias_system, add_maskable_positions=add_maskable_positions
            )
            s["passage"] = tag
            self.samples.append(s)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class QAPairsSFTDataset(TorchDataset):
    """Short-answer QA SFT from a list of (question, answer) strings (same template as GeneralQASFTDataset)."""

    def __init__(
        self,
        tokenizer,
        device_str,
        use_elias_system,
        qa_pairs,
        title="aux_fixed_story",
        passage_tag="aux_story_QA",
        add_maskable_positions=False,
    ):
        self.samples = []
        for i, (q, a) in enumerate(qa_pairs):
            s = _tokenize_general_qa_sft(
                tokenizer, device_str, q, a, use_elias_system, add_maskable_positions=add_maskable_positions
            )
            s["title"] = title
            s["passage"] = f"{passage_tag}_{i}"
            self.samples.append(s)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


FIXED_AUX_STORY_ID = 1100
# Second fixed auxiliary story for --many_train_other_QA (paraphrases + 10 QA; distinct from FIXED_AUX_STORY_ID).
FIXED_AUX_STORY_ID_2 = 42


# Direct-QA-via-embedding chat template.
# Eval and (V3) training share the same single-user-turn format. The embedding token
# <|reserved_special_token_10|> (id 128018) sits before the question; during training the
# (noisy) passage embedding is injected there, during eval the question embedding is injected.
DIRECT_QA_BRIEF_INSTR = (
    "Reply with only a word or short noun phrase. No sentences, no explanation."
    "\nIf you are not sure about the answer, Do NOT say 'I don't know'. Make your best guess."
)
DIRECT_QA_SYSTEM_WIKI = "You are a helpful assistant.\n" + DIRECT_QA_BRIEF_INSTR
DIRECT_QA_SYSTEM_CHAR = (
    "You are Elias Zhang! Engage with the user in a manner that is true to "
    "Elias Zhang's personality, preferences, and memories.\n" + DIRECT_QA_BRIEF_INSTR
)


def _direct_qa_chat_text(question, system_text, answer=None):
    """Build the chat template for direct-QA-via-embedding (single user turn).

    answer=None → eval (assistant header only, ready for generation).
    answer=str  → SFT (full template with assistant content and <|eot_id|>).
    """
    base = (
        f"<|start_header_id|>system<|end_header_id|>\n{system_text}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|><|reserved_special_token_10|> {question}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>"
    )
    if answer is None:
        return base
    return base + f"{answer}<|eot_id|>"


def _tokenize_direct_qa_sft(tokenizer, device_str, question, answer, system_text):
    """Tokenize one direct-QA-with-embedding SFT example, masking labels on prompt tokens."""
    text = _direct_qa_chat_text(question, system_text, answer=answer)
    tokenized = tokenizer(text, return_tensors="pt").to(device_str)
    input_ids = tokenized["input_ids"][0]
    attention_mask = tokenized["attention_mask"][0]
    labels = input_ids.clone()
    prompt_only = _direct_qa_chat_text(question, system_text, answer=None)
    user_len = tokenizer(prompt_only, return_tensors="pt")["input_ids"].shape[1]
    labels[:user_len] = -100
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


class DirectQAEmbeddingSFTDataset(TorchDataset):
    """SFT samples: <|reserved_special_token_10|> + question → answer, with brief-instruction system prompt.

    Each sample carries title=story_title, so the training loop's existing 128018 injection logic
    fires automatically (passage embedding with noise is injected at the special-token position).
    """

    def __init__(self, tokenizer, device_str, system_text, sft_titles, qa_pairs_per_title):
        self.samples = []
        for title in sft_titles:
            qa_pairs = qa_pairs_per_title.get(title, [])
            for q_idx, (q, a) in enumerate(qa_pairs):
                s = _tokenize_direct_qa_sft(tokenizer, device_str, q, a, system_text)
                s["title"] = title
                s["passage"] = f"qa_sft_{q_idx}"
                self.samples.append(s)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class DirectQAEmbeddingEvalDataset(TorchDataset):
    """Eval samples: <|reserved_special_token_10|> + question, brief-instr system, assistant header only.

    Each row is one (title, q_idx, question, answer); the eval loop injects the question embedding
    at the 128018 position and generates a brief answer.
    """

    def __init__(self, tokenizer, device_str, system_text, eval_titles, qa_pairs_per_title, q_per_story=1, seed=0):
        self.samples = []
        rng = random.Random(seed)
        for title in eval_titles:
            qa_pairs = qa_pairs_per_title.get(title, [])
            if not qa_pairs:
                continue
            n = min(q_per_story, len(qa_pairs))
            chosen = rng.sample(range(len(qa_pairs)), n)
            for q_idx in chosen:
                q, a = qa_pairs[q_idx]
                text = _direct_qa_chat_text(q, system_text, answer=None)
                tokenized = tokenizer(text, return_tensors="pt").to(device_str)
                self.samples.append({
                    "input_ids": tokenized["input_ids"][0],
                    "attention_mask": tokenized["attention_mask"][0],
                    "title": title,
                    "q_idx": q_idx,
                    "question": q,
                    "answer": a,
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def _direct_qa_eval_collate(batch):
    """Pad-right collate for direct-QA eval batches."""
    max_len = max(s["input_ids"].shape[0] for s in batch)
    bs = len(batch)
    ids = torch.zeros(bs, max_len, dtype=batch[0]["input_ids"].dtype, device=batch[0]["input_ids"].device)
    mask = torch.zeros(bs, max_len, dtype=batch[0]["attention_mask"].dtype, device=batch[0]["attention_mask"].device)
    for i, s in enumerate(batch):
        L = s["input_ids"].shape[0]
        ids[i, :L] = s["input_ids"]
        mask[i, :L] = s["attention_mask"]
    return {
        "input_ids": ids,
        "attention_mask": mask,
        "title": [s["title"] for s in batch],
        "q_idx": [s["q_idx"] for s in batch],
        "question": [s["question"] for s in batch],
        "answer": [s["answer"] for s in batch],
    }


def _pick_sft_subset_titles(all_titles, sft_frac, seed):
    """Deterministic random subset of titles (~sft_frac * N stories). seed couples to permutation_seed."""
    n = len(all_titles)
    k = int(round(sft_frac * n))
    if k <= 0:
        return []
    rng = random.Random(int(seed) * 1009 + 7)
    return sorted(rng.sample(list(all_titles), k))

# Paper Fig. 3 / §4.3 (Pan et al.): user = passage + instruction; assistant = prefix + clean passage; CE on passage only.
MASKED_AR_PAPER_USER_SUFFIX = "\n\nReturn the recovered masked passage."
MASKED_AR_PAPER_ASSIST_PREFIX = "Here is the recovered text:\n"


def _build_masked_ar_paper_chat_text(passage: str, system_style: str) -> str:
    user_text = passage + MASKED_AR_PAPER_USER_SUFFIX
    assistant_text = MASKED_AR_PAPER_ASSIST_PREFIX + passage
    if system_style == "character":
        return (
            f"<|start_header_id|>system<|end_header_id|>"
            f"You are Elias Zhang! Engage with the user in a manner that is true to Elias Zhang's personality, preferences, and memories."
            f"<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|>"
            f"{user_text}"
            f"<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>"
            f"{assistant_text}"
            f"<|eot_id|>"
        )
    if system_style == "wiki":
        return (
            f"<|start_header_id|>system<|end_header_id|>"
            f"You are a helpful assistant."
            f"<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|>"
            f"{user_text}"
            f"<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>"
            f"{assistant_text}"
            f"<|eot_id|>"
        )
    raise ValueError(f"system_style must be 'character' or 'wiki', got {system_style!r}")


def _masked_ar_paper_tokenize(passage: str, text: str, tokenizer, device):
    """Offsets: maskable = first passage span (user); labels = second passage span (assistant) only."""
    enc = tokenizer(text, return_tensors="pt", return_offsets_mapping=True)
    input_ids = enc["input_ids"][0].to(device)
    attention_mask = enc["attention_mask"][0].to(device)
    offsets = enc["offset_mapping"][0]

    idx1 = text.find(passage)
    if idx1 < 0:
        raise ValueError("passage substring not found in masked AR template (user)")
    idx2 = text.find(passage, idx1 + len(passage))
    if idx2 < 0:
        raise ValueError("passage substring not found twice in masked AR template (assistant)")

    user_end = idx1 + len(passage)
    asst_end = idx2 + len(passage)

    maskable = torch.zeros_like(input_ids, dtype=torch.bool)
    labels = torch.full_like(input_ids, -100)
    for i in range(len(input_ids)):
        cs, ce = int(offsets[i][0]), int(offsets[i][1])
        if max(cs, idx1) < min(ce, user_end):
            maskable[i] = True
        if max(cs, idx2) < min(ce, asst_end):
            labels[i] = input_ids[i]

    return input_ids, attention_mask, labels, maskable


class DatasetMaskedArPaper(TorchDataset):
    """Paper Fig. 3 layout: noisy passage in user, clean recovery in assistant; loss only on passage tokens in assistant."""

    def __init__(
        self,
        title_list,
        passage_list,
        tokenizer,
        device="cuda",
        use_theme=False,
        shuffle_prompts=False,
        finetuning_prompt=None,
        system_style="character",
    ):
        self.samples = []
        for title, passage in zip(title_list, passage_list):
            text = _build_masked_ar_paper_chat_text(passage, system_style)
            input_ids, attention_mask, labels, maskable = _masked_ar_paper_tokenize(passage, text, tokenizer, device)
            self.samples.append(
                {
                    "input_ids": input_ids,
                    "labels": labels,
                    "attention_mask": attention_mask,
                    "maskable_positions": maskable,
                    "title": title,
                    "passage": passage,
                }
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.samples[i] for i in idx]
        return self.samples[idx]


def _build_train_dataloader(dataset, batch_size, collate_fn, dist_rank=None, dist_world_size=None):
    """Shuffle train DataLoader, or DistributedSampler when dist_world_size>1 (per-rank local batch)."""
    if dist_world_size is not None and int(dist_world_size) > 1:
        sampler = DistributedSampler(
            dataset, num_replicas=int(dist_world_size), rank=int(dist_rank), shuffle=True
        )
        loader = DataLoader(
            dataset, batch_size=batch_size, sampler=sampler, shuffle=False, collate_fn=collate_fn
        )
        return loader, sampler
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    return loader, None


def collate_fn_masked_ar(batch):
    """Same as dataset_util.collate_fn plus padded maskable_positions (for --masked_AR paper format)."""
    pad_token_id = 128009
    input_ids = [b["input_ids"] for b in batch]
    labels = [b["labels"] for b in batch]
    attention_mask = [b["attention_mask"] for b in batch]
    maskable = [b["maskable_positions"] for b in batch]

    input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=pad_token_id)
    labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)
    attention_mask = torch.nn.utils.rnn.pad_sequence(attention_mask, batch_first=True, padding_value=0)
    maskable_positions = torch.nn.utils.rnn.pad_sequence(maskable, batch_first=True, padding_value=False)

    titles = [b["title"] for b in batch]
    passages = [b["passage"] for b in batch]
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
        "maskable_positions": maskable_positions,
        "titles": titles,
        "passages": passages,
    }


def _expand_paraphrase_rows_for_masked_dup(title_list, paraphrased_list, masked_duplicate_n: int):
    """Flatten paraphrased_list to (stories, titles).

    For each paraphrase text, emit (1 + masked_duplicate_n) identical rows (default n=0 → 10 rows/story).
    n=1 → 20 rows/story (duplicate once); n=3 → 40 rows/story. Masks are still independent per forward.
    """
    n_extra = int(masked_duplicate_n)
    if n_extra < 0:
        raise ValueError("masked_duplicate_n must be >= 0")
    repeats = 1 + n_extra
    stories = []
    titles = []
    for title, paragraphs in zip(title_list, paraphrased_list):
        for story in paragraphs:
            for _ in range(repeats):
                stories.append(story)
                titles.append(title)
    return stories, titles


def _get_training_dataloader_masked_ar_paper(
    dataset_name,
    tokenizer,
    Dataset_class,
    paraphrases=False,
    no_of_stories=50,
    word_count_range=(40, 50),
    max_token_length=100,
    permutation_seed=0,
    batch_size=2,
    device="cuda",
    old_dataset=False,
    use_theme=False,
    start_index=0,
    shuffle_prompts=False,
    num_of_paraphrases=10,
    masked_duplicate_n=0,
    dist_rank=None,
    dist_world_size=None,
):
    if old_dataset:
        raise RuntimeError("--masked_AR paper format is not supported with --old_dataset")
    dataset = load_dataset2(
        dataset_name=dataset_name,
        permutation=True,
        permutation_seed=permutation_seed,
        no_of_stories=no_of_stories,
        word_count_range=word_count_range,
        max_token_length=max_token_length,
        start_index=start_index,
        num_of_paraphrases=num_of_paraphrases,
    )
    if paraphrases:
        stories, titles = _expand_paraphrase_rows_for_masked_dup(
            dataset["title_list"], dataset["paraphrased_list"], masked_duplicate_n
        )
        story_raw_text_dataset = Dataset_class(
            titles, stories, tokenizer, device=device, use_theme=use_theme, shuffle_prompts=shuffle_prompts, finetuning_prompt=None
        )
    else:
        stories = dataset["passage_list"]
        story_raw_text_dataset = Dataset_class(
            dataset["title_list"], stories, tokenizer, device=device, use_theme=use_theme, shuffle_prompts=shuffle_prompts, finetuning_prompt=None
        )

    return _build_train_dataloader(
        story_raw_text_dataset, batch_size, collate_fn_masked_ar, dist_rank, dist_world_size
    )


def _elias_zhang_json_candidates():
    paths = []
    envp = os.environ.get("ELIAS_ZHANG_DATASET_PATH")
    if envp:
        paths.append(envp)
    here = os.path.dirname(os.path.abspath(__file__))
    paths.append(os.path.normpath(os.path.join(here, "..", "..", "dataset", "elias_zhang_dataset_with_paraphrases.json")))
    paths.append(os.path.join(REPO_ROOT, 'data', 'character_dataset.json'))
    return paths


def load_fixed_aux_story(story_id=FIXED_AUX_STORY_ID):
    """Load one story dict from elias_zhang_dataset_with_paraphrases.json (theme, paraphrases, qa_pairs)."""
    seen_file = False
    for path in _elias_zhang_json_candidates():
        if not os.path.isfile(path):
            continue
        seen_file = True
        with open(path, "r") as f:
            js = json.load(f)
        for s in js["stories"]:
            if s.get("story_id") == story_id:
                return s
    if not seen_file:
        raise FileNotFoundError(
            "Could not find elias_zhang_dataset_with_paraphrases.json (set ELIAS_ZHANG_DATASET_PATH). "
            f"Looking for story_id={story_id}."
        )
    raise KeyError(
        f"story_id={story_id} (fixed aux backup story) not found in any candidate JSON file."
    )


def get_training_dataloader_maybe_general_qa(
    dataset_name,
    tokenizer,
    TrainingDatasetClass,
    paraphrases,
    no_of_stories,
    start_index,
    word_count_range,
    max_token_length,
    permutation_seed,
    batch_size,
    device,
    old_dataset,
    use_theme,
    shuffle_prompts,
    general_qa,
    single_train_other_qa,
    many_train_other_qa,
    system_prompt,
    masked_ar=False,
    masked_duplicate_n=0,
    dist_rank=None,
    dist_world_size=None,
    direct_qa_sft_titles=None,
    direct_qa_sft_qa_pairs=None,
    direct_qa_system_text=None,
):
    """get_training_dataloader, optionally concatenating general QA SFT and/or fixed auxiliary stories (paraphrases + QA).

    Returns (data_loader, train_sampler) where train_sampler is a DistributedSampler or None.
    """
    # Direct-QA-via-embedding SFT subset (5% of in-batch stories get their QA pairs as SFT examples,
    # with <|reserved_special_token_10|> placeholder so the existing 128018 injection adds the
    # (noisy) passage embedding for that story at training time).
    direct_qa_sft_part = None
    if direct_qa_sft_titles and direct_qa_sft_qa_pairs and direct_qa_system_text:
        direct_qa_sft_part = DirectQAEmbeddingSFTDataset(
            tokenizer, device, direct_qa_system_text, direct_qa_sft_titles, direct_qa_sft_qa_pairs
        )

    if not general_qa and not single_train_other_qa and not many_train_other_qa:
        if masked_ar:
            return _get_training_dataloader_masked_ar_paper(
                dataset_name=dataset_name,
                tokenizer=tokenizer,
                Dataset_class=TrainingDatasetClass,
                paraphrases=paraphrases,
                no_of_stories=no_of_stories,
                word_count_range=word_count_range,
                max_token_length=max_token_length,
                permutation_seed=permutation_seed,
                batch_size=batch_size,
                device=device,
                old_dataset=old_dataset,
                use_theme=use_theme,
                start_index=start_index,
                shuffle_prompts=shuffle_prompts,
                num_of_paraphrases=10,
                masked_duplicate_n=masked_duplicate_n,
                dist_rank=dist_rank,
                dist_world_size=dist_world_size,
            )
        base_loader = get_training_dataloader(
            dataset_name,
            tokenizer,
            TrainingDatasetClass,
            paraphrases=paraphrases,
            no_of_stories=no_of_stories,
            start_index=start_index,
            word_count_range=word_count_range,
            max_token_length=max_token_length,
            permutation_seed=permutation_seed,
            batch_size=batch_size,
            device=device,
            old_dataset=old_dataset,
            use_theme=use_theme,
            shuffle_prompts=shuffle_prompts,
        )
        ds = base_loader.dataset
        if direct_qa_sft_part is not None:
            ds = ConcatDataset([ds, direct_qa_sft_part])
        if dist_world_size is not None and int(dist_world_size) > 1:
            sampler = DistributedSampler(
                ds, num_replicas=int(dist_world_size), rank=int(dist_rank), shuffle=True
            )
            return (
                DataLoader(
                    ds,
                    batch_size=batch_size,
                    sampler=sampler,
                    shuffle=False,
                    collate_fn=base_loader.collate_fn,
                ),
                sampler,
            )
        if direct_qa_sft_part is not None:
            return (
                DataLoader(
                    ds,
                    batch_size=batch_size,
                    shuffle=True,
                    collate_fn=base_loader.collate_fn,
                ),
                None,
            )
        return base_loader, None
    if old_dataset:
        raise RuntimeError(
            "--general_QA / --train_other_QA / --single_train_other_QA / --many_train_other_QA are not supported with --old_dataset"
        )
    if masked_ar and old_dataset:
        raise RuntimeError("--masked_AR paper format does not support --old_dataset")
    if (single_train_other_qa or many_train_other_qa) and not (
        "character" in dataset_name or dataset_name == "wiki"
    ):
        raise RuntimeError(
            "Auxiliary story training requires a character dataset (e.g. character_new) or wiki."
        )

    use_elias = bool(system_prompt and "character" in dataset_name)
    dataset = load_dataset2(
        dataset_name=dataset_name,
        permutation=True,
        permutation_seed=permutation_seed,
        no_of_stories=no_of_stories,
        word_count_range=word_count_range,
        max_token_length=max_token_length,
        start_index=start_index,
        num_of_paraphrases=10,
    )
    if paraphrases:
        stories, titles = _expand_paraphrase_rows_for_masked_dup(
            dataset["title_list"], dataset["paraphrased_list"], masked_duplicate_n
        )
        story_ds = TrainingDatasetClass(
            titles, stories, tokenizer, device=device, use_theme=use_theme, shuffle_prompts=shuffle_prompts, finetuning_prompt=None
        )
    else:
        story_ds = TrainingDatasetClass(
            dataset["title_list"], dataset["passage_list"], tokenizer, device=device, use_theme=use_theme, shuffle_prompts=shuffle_prompts, finetuning_prompt=None
        )

    parts = [story_ds]
    _mar_aux = bool(masked_ar)
    if general_qa:
        parts.append(GeneralQASFTDataset(tokenizer, device, use_elias, add_maskable_positions=_mar_aux))

    def _append_one_fixed_story(story_id, tag):
        fixed = load_fixed_aux_story(story_id)
        theme = fixed["theme"]
        par_list = list(fixed["paraphrases"])
        if masked_duplicate_n > 0:
            par_list = [p for p in par_list for _ in range(1 + int(masked_duplicate_n))]
        parts.append(
            TrainingDatasetClass(
                [theme] * len(par_list),
                par_list,
                tokenizer,
                device=device,
                use_theme=use_theme,
                shuffle_prompts=False,
                finetuning_prompt=None,
            )
        )
        qa_pairs = [(p["question"], p["answer"]) for p in fixed["qa_pairs"]]
        parts.append(
            QAPairsSFTDataset(
                tokenizer,
                device,
                use_elias,
                qa_pairs,
                title=f"aux_fixed_story_{tag}",
                passage_tag=f"aux_story_{tag}_QA",
                add_maskable_positions=_mar_aux,
            )
        )

    if many_train_other_qa:
        _append_one_fixed_story(FIXED_AUX_STORY_ID, "id1100")
        _append_one_fixed_story(FIXED_AUX_STORY_ID_2, f"id{FIXED_AUX_STORY_ID_2}")
    elif single_train_other_qa:
        _append_one_fixed_story(FIXED_AUX_STORY_ID, "id1100")

    combined = ConcatDataset(parts)
    cfn = collate_fn_masked_ar if masked_ar else collate_fn
    return _build_train_dataloader(combined, batch_size, cfn, dist_rank, dist_world_size)


def compute_scheduled_lr(
    epoch_idx,
    base_lr,
    lr_scheduler,
    num_train_epochs,
    lr_warmup_epochs,
    lr_decay_start_epoch,
    lr_min_ratio,
):
    """Per-epoch LR (0-based epoch_idx). lr_decay_start_epoch is 1-based (first epoch where cosine decay applies)."""
    if lr_scheduler in (None, "constant"):
        return float(base_lr)
    if lr_scheduler != "warmup_hold_cosine":
        raise ValueError(f"Unknown lr_scheduler: {lr_scheduler!r}")
    base_lr = float(base_lr)
    w = max(int(lr_warmup_epochs), 0)
    if w > 0 and epoch_idx < w:
        return base_lr * (epoch_idx + 1) / w
    decay_start_0 = int(lr_decay_start_epoch) - 1
    lr_min = base_lr * float(lr_min_ratio)
    if epoch_idx < decay_start_0:
        return base_lr
    if num_train_epochs <= decay_start_0:
        return base_lr
    span = max((num_train_epochs - 1) - decay_start_0, 1)
    progress = (epoch_idx - decay_start_0) / span
    progress = min(1.0, max(0.0, progress))
    cos_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr_min + (base_lr - lr_min) * cos_factor


def _masked_ar_apply(input_ids, labels, attention_mask, mask_ratio, mask_id, maskable=None):
    """Randomly replace mask_ratio of maskable tokens with mask_id; labels unchanged.

    Paper Fig. 3: maskable = user-passage tokens only; assistant (clean) unchanged; loss on passage in assistant.
    If maskable is None, falls back to all supervised label positions.
    """
    if maskable is None:
        maskable = (labels != -100) & attention_mask.bool()
    else:
        maskable = maskable.bool() & attention_mask.bool()
    if not maskable.any():
        return input_ids, {"n_maskable": 0, "n_masked": 0, "empirical_mask_frac": 0.0, "mask_ratio": float(mask_ratio)}
    probs = torch.rand_like(input_ids.float())
    masked = (probs < mask_ratio) & maskable
    n_maskable = int(maskable.sum().item())
    n_masked = int(masked.sum().item())
    out = input_ids.masked_fill(masked, int(mask_id))
    emp = n_masked / n_maskable if n_maskable else 0.0
    return out, {
        "n_maskable": n_maskable,
        "n_masked": n_masked,
        "empirical_mask_frac": emp,
        "mask_ratio": float(mask_ratio),
    }


def _print_masked_ar_paper_fig3_example(
    tokenizer,
    train_device,
    *,
    dataset_name: str,
    paraphrases: bool,
    word_count_range,
    max_token_length: int,
    permutation_seed: int,
    start_index: int,
    masked_ar_t: float,
    masked_ar_t_mode: str,
    masked_ar_t_range: tuple,
    masked_ar_mask_id: int,
    char_limit: int = 3500,
):
    """One-time log: real narrative passage in paper Fig. 3 layout with noise on user passage only.

    Training DataLoader may interleave aux QA (ConcatDataset); batch 0 is not always this format.
    """
    system_style = "wiki" if dataset_name == "wiki" else "character"
    ds = load_dataset2(
        dataset_name=dataset_name,
        permutation=True,
        permutation_seed=permutation_seed,
        no_of_stories=1,
        word_count_range=word_count_range,
        max_token_length=max_token_length,
        start_index=start_index,
        num_of_paraphrases=10,
    )
    title = ds["title_list"][0]
    if paraphrases:
        passage = ds["paraphrased_list"][0][0]
    else:
        passage = ds["passage_list"][0]

    dev = str(train_device)
    text = _build_masked_ar_paper_chat_text(passage, system_style)
    input_ids, attention_mask, labels, maskable = _masked_ar_paper_tokenize(passage, text, tokenizer, dev)
    input_ids_b = input_ids.unsqueeze(0)
    labels_b = labels.unsqueeze(0)
    attention_mask_b = attention_mask.unsqueeze(0)
    maskable_b = maskable.unsqueeze(0)

    mask_ratio = float(masked_ar_t)
    if masked_ar_t_mode == "sample":
        lo, hi = float(masked_ar_t_range[0]), float(masked_ar_t_range[1])
        mask_ratio = lo + (hi - lo) * torch.rand(1).item()
    noisy_ids, stats = _masked_ar_apply(
        input_ids_b.clone(),
        labels_b,
        attention_mask_b,
        mask_ratio,
        masked_ar_mask_id,
        maskable=maskable_b,
    )

    clean_txt = tokenizer.decode(input_ids.tolist(), skip_special_tokens=False)
    noisy_txt = tokenizer.decode(noisy_ids[0].tolist(), skip_special_tokens=False)
    try:
        msk_repr = tokenizer.decode([masked_ar_mask_id], skip_special_tokens=False)
    except Exception:
        msk_repr = "?"

    print(
        "\nmasked_AR | === paper Fig. 3 example (first training-story passage; not shuffled batch order) ===\n"
        f"masked_AR | title: {title!r}\n"
        f"masked_AR | mask_id={masked_ar_mask_id} decoded={msk_repr!r}\n"
        f"masked_AR | mode={masked_ar_t_mode}  mask_ratio used={stats['mask_ratio']:.6f}  "
        f"masked_tokens={stats['n_masked']}/{stats['n_maskable']}  empirical_frac={stats['empirical_mask_frac']:.4f}\n"
        "masked_AR | Layout: user = passage + 'Return the recovered masked passage.'; "
        "assistant = 'Here is the recovered text:\\n' + passage; CE only on assistant passage; "
        "Bernoulli noise only on the **user** passage tokens (maskable_positions).\n"
        f"masked_AR | --- raw passage excerpt (first 500 chars) ---\n{passage[:500]!s}\n"
        f"masked_AR | --- full sequence decode clean (trunc {char_limit} chars) ---\n{clean_txt[:char_limit]}\n"
        f"masked_AR | --- same after mask noise on user passage only (trunc {char_limit} chars) ---\n{noisy_txt[:char_limit]}\n"
        "masked_AR | (Look for mask token above in the **first** passage copy inside user; assistant passage stays clean.)\n"
        "masked_AR | === end paper Fig. 3 example ===\n"
    )


def main(config):
    tuning_mode = config["tuning_mode"]
    num_lora_layers = config["num_lora_layers"]
    lora_indices_str = config["lora_indices"]
    lora_target_modules = config["lora_target_modules"]
    
    lora_indices = get_lora_indices(num_lora_layers, lora_indices_str)
    lora_layers = [f"model.layers.{i}.{module}" for i in lora_indices for module in lora_target_modules.split(",")]
    
    lora_r = config["lora_r"]
    seed = config["seed"]
    lambda_l2 = config["lambda_l2"]
    lambda_ewc = config["lambda_ewc"]
    max_change_norm = config["max_change_norm"]
    epoch_sweep = config["epoch_sweep"]
    epoch_eval_interval = config.get("epoch_eval_interval", 1)
    dataset_name = config["dataset_name"]
    no_of_stories = config["no_of_stories"]
    word_count_range = config["word_count_range"]
    max_token_length = config["max_token_length"]
    learning_rate = config["learning_rate"]
    gradient_accumulation_steps = config["gradient_accumulation_steps"]
    batch_size = config["batch_size"]
    shuffle_prompts = config["shuffle_prompts"]
    num_train_epochs = config["num_train_epochs"]
    model_name = config["model_name"]
    old_dataset = config["old_dataset"]
    use_theme = config["use_theme"]
    paraphrases = config["paraphrases"]
    early_stop_threshold = config["early_stop_threshold"]
    patience = config["patience"]
    lora_alpha_factor = config["lora_alpha_factor"]
    lr_scheduler = config.get("lr_scheduler", "constant")
    lr_warmup_epochs = int(config.get("lr_warmup_epochs", 2))
    lr_decay_start_epoch = int(config.get("lr_decay_start_epoch", 9))
    lr_min_ratio = float(config.get("lr_min_ratio", 0.1))
    output_dir = config["output_dir"]
    ckpt_dir = config.get("ckpt_dir", "") or output_dir  # netscratch path for 16GB checkpoints
    total_stories = config["total_stories"]
    mmlu_evaluation = config["mmlu_evaluation"]
    wiki_ppl_evaluation = config["wiki_ppl_evaluation"]
    evaluate_QA = config["evaluate_QA"]
    evaluate_theme_recall = config["evaluate_theme_recall"]
    evaluate_question_reconstruction = config.get("evaluate_question_reconstruction", False)
    early_stop = config["early_stop"]
    early_stop_q_emb = config.get("early_stop_q_emb", False)
    system_prompt = config["system_prompt"]
    prepend_title = config["prepend_title"]
    gpt_judge_qa = config.get("gpt_judge_qa", True)
    general_qa = config.get("general_QA", False)
    single_train_other_qa = config.get("single_train_other_QA", False) or config.get("train_other_QA", False)
    many_train_other_qa = config.get("many_train_other_QA", False)
    masked_ar = config.get("masked_AR", False)
    masked_duplicate_n = int(config.get("masked_duplicate_n", 0))
    if bool(config.get("masked_duplicate_paraphrases", False)) and masked_duplicate_n == 0:
        masked_duplicate_n = 1
    masked_ar_t = float(config.get("masked_ar_t", 0.35))
    masked_ar_t_mode = config.get("masked_ar_t_mode", "fixed")
    masked_ar_t_range = tuple(config.get("masked_ar_t_range", (0.05, 0.95)))
    masked_ar_mask_id = int(config.get("masked_ar_mask_id", 128013))
    eval_subset_qa = int(config.get("eval_subset_QA") or 0)
    if single_train_other_qa and many_train_other_qa:
        raise RuntimeError("Config cannot set both single_train_other_QA and many_train_other_QA.")

    multistory_batch_training = bool(config.get("multistory_batch_training", False))
    embedding_training_batch = bool(config.get("embedding_training_batch", False))
    embedding_noise_std = float(config.get("embedding_noise_std", 0.0))
    # Systematic shift along the passage unit vector before adding isotropic noise.
    # Empirically: E[delta · p_hat] ≈ -0.205 (from ely_emb_analysis.py results).
    embedding_noise_mean_shift = float(config.get("embedding_noise_mean_shift", 0.0))
    # If > embedding_noise_std, sample the actual noise std uniformly from
    # [embedding_noise_std, embedding_noise_std_max] each training step.
    # Set embedding_noise_std=0 and embedding_noise_std_max=0.038 for
    # Uniform(0, 0.038) — covers the full empirical delta range (p95 L2 ≈ 0.84).
    embedding_noise_std_max = float(config.get("embedding_noise_std_max", 0.0))
    embedding_clean_fraction = float(config.get("embedding_clean_fraction", 0.0))
    evaluate_direct_qa_with_embedding = bool(config.get("evaluate_direct_qa_with_embedding", False))
    direct_qa_sft_frac = float(config.get("direct_qa_sft_frac", 0.0))
    if embedding_training_batch and masked_ar:
        raise RuntimeError("--embedding_training_batch and --masked_AR are mutually exclusive.")
    if evaluate_direct_qa_with_embedding and not embedding_training_batch:
        raise RuntimeError("--evaluate_direct_qa_with_embedding requires --embedding_training_batch.")
    if direct_qa_sft_frac > 0 and not embedding_training_batch:
        raise RuntimeError("--direct_qa_sft_frac requires --embedding_training_batch.")
    if multistory_batch_training:
        if total_stories % no_of_stories != 0:
            raise RuntimeError(
                "multistory_batch_training: --total_stories must be divisible by --no_of_stories "
                "(one outer chunk = no_of_stories narrative stories)."
            )

    if masked_ar:
        if prepend_title:
            raise RuntimeError("--masked_AR uses paper Fig. 3 chat layout; omit --prepend_title")
        if not system_prompt:
            raise RuntimeError("--masked_AR paper format requires --system_prompt")
        if "character" in dataset_name:
            TrainingDatasetClass = functools.partial(DatasetMaskedArPaper, system_style="character")
            QADatasetClass = Dataset_question_short_answer_newcharacter
            ThemeRecallDatasetClass = Dataset_theme_recall_newcharacter
        elif dataset_name == "wiki":
            TrainingDatasetClass = functools.partial(DatasetMaskedArPaper, system_style="wiki")
            qa_title_context = config.get("qa_title_context", False)
            if qa_title_context:
                QADatasetClass = Dataset_question_short_answer_wiki_title_context
            else:
                QADatasetClass = Dataset_question_short_answer_wiki_system
            ThemeRecallDatasetClass = Dataset_theme_recall
        else:
            raise RuntimeError("--masked_AR requires --dataset_name character_new (or character*) or wiki")
    elif prepend_title:
        if system_prompt and "character" in dataset_name:
            TrainingDatasetClass = Dataset_training_prepend_title_newcharacter
            QADatasetClass = Dataset_question_short_answer_newcharacter
            ThemeRecallDatasetClass = Dataset_theme_recall_newcharacter
            PromptRecallDatasetClass = Dataset_prompt_recall_prepend_title_newcharacter
        else:
            TrainingDatasetClass = Dataset_training_prepend_title
            QADatasetClass = Dataset_question_short_answer
            ThemeRecallDatasetClass = Dataset_theme_recall
            PromptRecallDatasetClass = Dataset_prompt_recall_prepend_title
    else:
        if system_prompt and "character" in dataset_name:
            TrainingDatasetClass = Dataset_random_prompts_newcharacter
            QADatasetClass = Dataset_question_short_answer_newcharacter
            ThemeRecallDatasetClass = Dataset_theme_recall_newcharacter
        elif system_prompt and dataset_name == "wiki":
            TrainingDatasetClass = Dataset_random_prompts_wiki_system
            qa_title_context = config.get("qa_title_context", False)
            if qa_title_context:
                QADatasetClass = Dataset_question_short_answer_wiki_title_context
            else:
                QADatasetClass = Dataset_question_short_answer_wiki_system
            ThemeRecallDatasetClass = Dataset_theme_recall
        else:
            TrainingDatasetClass = Dataset_random_prompts
            QADatasetClass = Dataset_question_short_answer
            ThemeRecallDatasetClass = Dataset_theme_recall

    if ThemeRecallDatasetClass is Dataset_theme_recall_newcharacter:
        QuestionRecallDatasetClass = Dataset_question_recall_newcharacter
    else:
        QuestionRecallDatasetClass = Dataset_question_recall

    if embedding_training_batch:
        TrainingDatasetClass = Dataset_embedding_prompts

    set_seed(seed)

    world_size, rank, local_rank, is_main = _dist_setup()
    if general_qa and is_main:
        print(
            "general_QA: appending 5 fixed short-answer QA SFT examples to the training set (ConcatDataset; shuffled with story batches)."
        )
    if single_train_other_qa and is_main:
        print(
            f"single_train_other_QA / train_other_QA: appending paraphrases + QA SFT from fixed story_id={FIXED_AUX_STORY_ID} to the training set."
        )
    if many_train_other_qa and is_main:
        print(
            f"many_train_other_QA: appending paraphrases + QA SFT from fixed story_id={FIXED_AUX_STORY_ID} "
            f"and story_id={FIXED_AUX_STORY_ID_2} to the training set."
        )
    if masked_ar and is_main:
        if masked_ar_t_mode == "sample":
            lo, hi = masked_ar_t_range[0], masked_ar_t_range[1]
            t_desc = f"t~U({lo:g},{hi:g}) per batch"
        else:
            t_desc = f"fixed t={masked_ar_t:g}"
        dup_note = ""
        if masked_duplicate_n > 0:
            dup_note = (
                f" | masked_duplicate_n={masked_duplicate_n}: each paraphrase appears {1 + masked_duplicate_n} times "
                f"({10 * (1 + masked_duplicate_n)} rows/story from 10 paraphrases); "
                "mask noise is torch.rand_like per forward (duplicate rows get independent masks)."
            )
        print(
            f"masked_AR (paper Fig. 3): user = passage + '{MASKED_AR_PAPER_USER_SUFFIX.strip()}'; "
            f"assistant = '{MASKED_AR_PAPER_ASSIST_PREFIX.strip()}' + passage; "
            f"loss on passage tokens only; user-passage tokens → mask_id={masked_ar_mask_id} "
            f"({t_desc}; mode={masked_ar_t_mode}; arXiv:2510.09885).{dup_note}"
        )
    use_fsdp_lora = world_size > 1 and tuning_mode == "lora"
    train_batch_size = batch_size
    if use_fsdp_lora:
        if batch_size % world_size != 0:
            raise RuntimeError(
                "Multi-GPU LoRA (FSDP): --batch_size must be divisible by WORLD_SIZE so the effective "
                "global batch matches single-GPU training (per-GPU batch = batch_size / WORLD_SIZE)."
            )
        train_batch_size = batch_size // world_size
        if is_main:
            print(
                f"Multi-GPU LoRA (FSDP): global batch_size={batch_size}, per-GPU batch={train_batch_size} "
                f"(WORLD_SIZE={world_size}). Gradients match a single process with batch_size={batch_size}."
            )

    train_device = torch.device(f"cuda:{local_rank}")
    use_fsdp = world_size > 1 and tuning_mode in ("full", "lora")
    # FSDP: tensors must live on this process's GPU (not default cuda:0).
    dl_device = str(train_device) if use_fsdp else "cuda"

    os.makedirs(output_dir, exist_ok=True)
    if is_main:
        os.makedirs(output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if use_fsdp and tuning_mode == "full":
        # Full finetune on 2+ GPUs: FSDP shards weights + optimizer states (avoids single-GPU OOM).
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        )
        ref_state_dict_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model = model.to(torch.bfloat16)
        model = _wrap_fsdp_full(model, local_rank)
        original_params = None
    elif use_fsdp and tuning_mode == "lora":
        # Base model on each rank (identical); LoRA adapters applied inside the training loop then FSDP-wrapped.
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        )
        model = model.to(train_device)
        original_params = {name: param.clone().detach() for name, param in model.named_parameters()}
        ref_state_dict_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        original_params = {name: param.clone().detach() for name, param in model.named_parameters()}
        ref_state_dict_cpu = None

    torch.cuda.empty_cache()

    # Frozen copy of embedding weight for injection (LoRA never updates embed_tokens).
    if embedding_training_batch:
        if use_fsdp and tuning_mode == "full" and ref_state_dict_cpu is not None:
            # model is already FSDP-wrapped; embed_tokens.weight is a sharded 1-D flat param
            # outside summon_full_params. Use the pre-wrap CPU copy instead.
            _embed_w_frozen = ref_state_dict_cpu["model.embed_tokens.weight"].clone()
        else:
            _embed_w_frozen = model.model.embed_tokens.weight.detach().clone()

    mode_suffix = tuning_mode
    if tuning_mode == "lora":
        mode_suffix = f"lora_layers_{num_lora_layers}"
    sweep_suffix = "_epoch_sweep" if epoch_sweep else ""
    system_prompt_suffix = "_system_prompt" if system_prompt else ""
    prepend_title_suffix = "_prepend_title" if prepend_title else ""
    qa_title_context = config.get("qa_title_context", False)
    qa_title_context_suffix = "_qa_title_context" if qa_title_context else ""
    ewc_suffix = f"_EWC_{lambda_ewc}" if lambda_ewc > 0 else ""
    lr_sched_suffix = ""
    if lr_scheduler == "warmup_hold_cosine":
        lr_sched_suffix = f"_lrsched_whc_w{lr_warmup_epochs}_d{lr_decay_start_epoch}_minr{lr_min_ratio}"
    masked_ar_suffix = ""
    if masked_ar:
        if masked_ar_t_mode == "sample":
            lo, hi = masked_ar_t_range[0], masked_ar_t_range[1]
            masked_ar_suffix = f"_maskedAR_paperFig3_sample_U{lo:g}_{hi:g}"
        else:
            masked_ar_suffix = f"_maskedAR_paperFig3_fixed_t{masked_ar_t:g}"
    dup_para_suffix = f"_dupN{masked_duplicate_n}" if masked_duplicate_n > 0 else ""
    lr_suffix = f"_lr_{learning_rate}{lr_sched_suffix}"
    output_filename = f"{output_dir}/dataset_{dataset_name}_results_{mode_suffix}_no_of_stories_{no_of_stories}_paraphrases_{paraphrases}_use_theme_{use_theme}_seed_{seed}{sweep_suffix}{system_prompt_suffix}{prepend_title_suffix}{qa_title_context_suffix}{ewc_suffix}{lr_suffix}{dup_para_suffix}{masked_ar_suffix}.json"
    story_start_index = int(config.get("story_start_index", 0))
    results = None
    start_index = story_start_index
    if is_main:
        if os.path.exists(output_filename):
            print(f"Loading existing results from {output_filename}")
            with open(output_filename, 'r') as f:
                results = json.load(f)
            start_index = results["start_index"][-1] + no_of_stories
            if "qa_judge_summary" not in results:
                results["qa_judge_summary"] = []
            if "question_recall_results" not in results:
                results["question_recall_results"] = []
        else:
            results = defaultdict(list)
            results["config"] = config
            results["qa_judge_summary"] = []
            start_index = story_start_index
    if use_fsdp and (lambda_l2 > 0 or lambda_ewc > 0):
        raise RuntimeError("FSDP multi-GPU path does not support lambda_l2 or lambda_ewc yet (Fisher/L2 need unshard).")
    if world_size > 1:
        start_list = [start_index]
        dist.broadcast_object_list(start_list, src=0)
        start_index = start_list[0]

    saved_adapter_epochs = []  # (epoch, ckpt_dir) for post-training degradation eval

    for total_runs, start_index in tqdm(
        enumerate(range(start_index, total_stories, no_of_stories)),
        disable=not is_main,
    ):
        # GPT-judge QA eval: optional random subset of stories in this chunk (reproducible via subset_seed).
        qa_story_count = no_of_stories
        if evaluate_QA and eval_subset_qa > 0:
            qa_story_count = min(eval_subset_qa, no_of_stories)
        qa_loader_stories = qa_story_count if evaluate_QA else no_of_stories
        eval_qa_subset_seed = int(seed) + int(start_index)
        if is_main and evaluate_QA and eval_subset_qa > 0:
            print(
                f"eval_subset_QA: QA eval on {qa_story_count} random stories of {no_of_stories} in chunk "
                f"(start_index={start_index}, subset_seed={eval_qa_subset_seed}); GPT judge items ≈ {qa_story_count * 10}."
            )
        if evaluate_QA or prepend_title:
            if evaluate_QA and eval_subset_qa > 0 and qa_story_count < no_of_stories:
                QA_data_loader = get_testing_dataloader_random_story_subset(
                    dataset_name,
                    tokenizer,
                    QADatasetClass,
                    no_of_stories,
                    qa_story_count,
                    word_count_range=word_count_range,
                    max_token_length=max_token_length,
                    permutation_seed=seed,
                    batch_size=200,
                    device=dl_device,
                    old_dataset=old_dataset,
                    start_index=start_index,
                    subset_seed=eval_qa_subset_seed,
                )
            else:
                QA_data_loader = get_testing_dataloader(
                    dataset_name,
                    tokenizer,
                    QADatasetClass,
                    no_of_stories=qa_loader_stories,
                    start_index=start_index,
                    word_count_range=word_count_range,
                    max_token_length=max_token_length,
                    permutation_seed=seed,
                    batch_size=200,
                    device=dl_device,
                    old_dataset=old_dataset,
                )
        else:
            QA_data_loader = None
        theme_recall_data_loader = get_testing_dataloader(dataset_name, tokenizer, ThemeRecallDatasetClass, no_of_stories=no_of_stories, start_index=start_index, word_count_range=word_count_range, max_token_length=max_token_length, permutation_seed=seed, batch_size=200, device=dl_device, old_dataset=old_dataset) if (evaluate_theme_recall or prepend_title) else None
        question_recall_data_loader = get_testing_dataloader(dataset_name, tokenizer, QuestionRecallDatasetClass, no_of_stories=no_of_stories, start_index=start_index, word_count_range=word_count_range, max_token_length=max_token_length, permutation_seed=seed, batch_size=200, device=dl_device, old_dataset=old_dataset) if evaluate_question_reconstruction else None

        if embedding_training_batch:
            _ds_raw = load_dataset2(
                dataset_name=dataset_name, permutation=True, permutation_seed=seed,
                no_of_stories=no_of_stories, word_count_range=word_count_range,
                max_token_length=max_token_length, start_index=start_index, num_of_paraphrases=10,
            )
            # Cache Qwen embeddings to avoid recomputing on every run
            import hashlib, pickle
            _emb_cache_dir = os.path.join(REPO_ROOT, 'output', 'qwen_emb_cache')
            _cache_key = f"{dataset_name}_N{no_of_stories}_seed{seed}_start{start_index}_wc{'_'.join(str(w) for w in word_count_range)}_mt{max_token_length}"
            _cache_path = os.path.join(_emb_cache_dir, f"{_cache_key}.pkl")
            _cache_hit = False
            if os.path.exists(_cache_path):
                try:
                    with open(_cache_path, "rb") as _cf:
                        _cached = pickle.load(_cf)
                    passage_embeddings = _cached["passage_embeddings"]
                    question_embeddings = _cached["question_embeddings"]
                    _cache_hit = True
                    if is_main:
                        print(f"Loaded cached Qwen embeddings from {_cache_path} ({len(passage_embeddings)} passages, {len(question_embeddings)} question sets)", flush=True)
                except Exception as _e:
                    if is_main:
                        print(f"Cache load failed ({_e}), recomputing...", flush=True)
            if not _cache_hit:
                if is_main:
                    print(f"Building Qwen3-Embedding-0.6B embeddings for {len(_ds_raw['passage_list'])} stories (start_index={start_index})...", flush=True)
                _qwen = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cpu")
                # Passage embeddings
                _emb_vecs = _qwen.encode(_ds_raw["passage_list"], prompt_name="query", convert_to_tensor=True)
                _emb_vecs = _emb_vecs.to(torch.float32).cpu().numpy()
                passage_embeddings = {t: v for t, v in zip(_ds_raw["title_list"], _emb_vecs)}
                del _emb_vecs
                # Question embeddings: encode all questions in a single batched call, then split by story
                _all_q_texts = []
                _story_q_ranges = {}  # title -> (start, end) in _all_q_texts
                for _t, _qa_list in zip(_ds_raw["title_list"], _ds_raw["QA_lists"]):
                    if _qa_list:
                        _start = len(_all_q_texts)
                        _all_q_texts.extend([_qa[0] for _qa in _qa_list])
                        _story_q_ranges[_t] = (_start, len(_all_q_texts))
                if _all_q_texts:
                    if is_main:
                        print(f"Encoding {len(_all_q_texts)} question embeddings...", flush=True)
                    _q_vecs_all = _qwen.encode(_all_q_texts, prompt_name="query", convert_to_tensor=True)
                    _q_vecs_all = _q_vecs_all.to(torch.float32).cpu().numpy()
                    question_embeddings = {
                        _t: [_q_vecs_all[j] for j in range(_s, _e)]
                        for _t, (_s, _e) in _story_q_ranges.items()
                    }
                    del _q_vecs_all
                else:
                    question_embeddings = {}
                # Save to cache
                os.makedirs(_emb_cache_dir, exist_ok=True)
                try:
                    with open(_cache_path, "wb") as _cf:
                        pickle.dump({"passage_embeddings": passage_embeddings, "question_embeddings": question_embeddings}, _cf)
                    if is_main:
                        print(f"Saved Qwen embeddings to cache: {_cache_path}", flush=True)
                except Exception as _e:
                    if is_main:
                        print(f"Warning: failed to save embedding cache ({_e})", flush=True)
                del _qwen
            # Capture per-title QA pairs and the title order BEFORE freeing _ds_raw, so we can build
            # the direct-QA SFT subset (training) and the direct-QA-via-embedding eval loader.
            _qa_pairs_per_title = {
                _t: [(_qa[0], _qa[1]) for _qa in (_qa_list or [])]
                for _t, _qa_list in zip(_ds_raw["title_list"], _ds_raw["QA_lists"])
            }
            _all_chunk_titles = list(_ds_raw["title_list"])
            del _ds_raw
            gc.collect()
            torch.cuda.empty_cache()
            embedding_recall_data_loader = get_testing_dataloader(
                dataset_name, tokenizer, Dataset_embedding_recall,
                no_of_stories=no_of_stories, start_index=start_index,
                word_count_range=word_count_range, max_token_length=max_token_length,
                permutation_seed=seed, batch_size=20, device=dl_device, old_dataset=old_dataset,
            )

            # Direct-QA setup: deterministic SFT subset + brief-instruction system text + eval loader.
            _direct_qa_system_text = DIRECT_QA_SYSTEM_CHAR if "character" in dataset_name else DIRECT_QA_SYSTEM_WIKI
            _direct_qa_sft_titles = _pick_sft_subset_titles(_all_chunk_titles, direct_qa_sft_frac, seed) if direct_qa_sft_frac > 0 else []
            _direct_qa_sft_titles_set = set(_direct_qa_sft_titles)
            _direct_qa_eval_titles = [t for t in _all_chunk_titles if t not in _direct_qa_sft_titles_set]
            if is_main:
                print(
                    f"direct_qa: sft_frac={direct_qa_sft_frac} → {len(_direct_qa_sft_titles)} SFT titles, "
                    f"{len(_direct_qa_eval_titles)} eval titles; system='{_direct_qa_system_text[:60].replace(chr(10),' / ')}...'",
                    flush=True,
                )
            if evaluate_direct_qa_with_embedding and _direct_qa_eval_titles:
                _direct_qa_eval_dataset = DirectQAEmbeddingEvalDataset(
                    tokenizer, dl_device, _direct_qa_system_text,
                    _direct_qa_eval_titles, _qa_pairs_per_title, q_per_story=1, seed=seed,
                )
                direct_qa_eval_loader = DataLoader(
                    _direct_qa_eval_dataset, batch_size=20, shuffle=False,
                    collate_fn=_direct_qa_eval_collate,
                )
            else:
                direct_qa_eval_loader = None
            # Sanity-check loader on the SFT subset (V3 only)
            if evaluate_direct_qa_with_embedding and _direct_qa_sft_titles:
                _direct_qa_sft_eval_dataset = DirectQAEmbeddingEvalDataset(
                    tokenizer, dl_device, _direct_qa_system_text,
                    _direct_qa_sft_titles, _qa_pairs_per_title, q_per_story=1, seed=seed,
                )
                direct_qa_sft_eval_loader = DataLoader(
                    _direct_qa_sft_eval_dataset, batch_size=20, shuffle=False,
                    collate_fn=_direct_qa_eval_collate,
                )
            else:
                direct_qa_sft_eval_loader = None
        else:
            passage_embeddings = None
            question_embeddings = None
            embedding_recall_data_loader = None
            _direct_qa_system_text = None
            _direct_qa_sft_titles = []
            _qa_pairs_per_title = {}
            direct_qa_eval_loader = None
            direct_qa_sft_eval_loader = None

        previous_story_params = None
        story_actual_epochs = []
        
        fisher = None
        ewc_reference_params = None
        
        # Sequential CL (default): one loader story at a time, LoRA reset per story.
        # multistory_batch_training: one loader with no_of_stories narrative rows (shuffled batches), single inner pass.
        story_indices = [0] if multistory_batch_training else list(range(no_of_stories))
        for story_idx in story_indices:
            train_loader_n = no_of_stories if multistory_batch_training else 1
            train_loader_start = start_index if multistory_batch_training else start_index + story_idx
            data_loader, train_sampler = get_training_dataloader_maybe_general_qa(
                dataset_name,
                tokenizer,
                TrainingDatasetClass,
                paraphrases=paraphrases,
                no_of_stories=train_loader_n,
                start_index=train_loader_start,
                word_count_range=word_count_range,
                max_token_length=max_token_length,
                permutation_seed=seed,
                batch_size=train_batch_size,
                device=dl_device,
                old_dataset=old_dataset,
                use_theme=use_theme,
                shuffle_prompts=shuffle_prompts,
                general_qa=general_qa,
                single_train_other_qa=single_train_other_qa,
                many_train_other_qa=many_train_other_qa,
                system_prompt=system_prompt,
                masked_ar=masked_ar,
                masked_duplicate_n=masked_duplicate_n,
                dist_rank=rank if use_fsdp_lora else None,
                dist_world_size=world_size if use_fsdp_lora else None,
                direct_qa_sft_titles=_direct_qa_sft_titles if direct_qa_sft_frac > 0 else None,
                direct_qa_sft_qa_pairs=_qa_pairs_per_title if direct_qa_sft_frac > 0 else None,
                direct_qa_system_text=_direct_qa_system_text if direct_qa_sft_frac > 0 else None,
            )

            # --- Resume detection: find latest checkpoint in ckpt_dir ---
            _resume_epoch = -1
            _resume_ckpt_dir = None
            if embedding_training_batch:
                _pfx = "adapter_epoch" if tuning_mode == "lora" else "checkpoint_epoch"
                _valid_marker = "adapter_config.json" if tuning_mode == "lora" else "model_state.pt"
                _resume_search_dir = ckpt_dir
                try:
                    for _d_name in os.listdir(_resume_search_dir):
                        if not _d_name.startswith(_pfx):
                            continue
                        _d = os.path.join(_resume_search_dir, _d_name)
                        if not os.path.isdir(_d):
                            continue
                        try:
                            _ep = int(_d_name[len(_pfx):])
                            if os.path.exists(os.path.join(_d, _valid_marker)) and _ep > _resume_epoch:
                                _resume_epoch = _ep
                                _resume_ckpt_dir = _d
                        except ValueError:
                            pass
                except FileNotFoundError:
                    pass
                if is_main and _resume_epoch >= 0:
                    print(f"[Resume] Checkpoint found: epoch {_resume_epoch} → {_resume_ckpt_dir}", flush=True)
                    print(f"[Resume] Resuming training from epoch {_resume_epoch + 1}", flush=True)

            if tuning_mode == "lora":
                if _resume_ckpt_dir is not None:
                    from peft import PeftModel as _PeftModel
                    training_model = _PeftModel.from_pretrained(model, _resume_ckpt_dir, is_trainable=True)
                    if is_main:
                        print(f"[Resume] Loaded LoRA adapter weights from {_resume_ckpt_dir}", flush=True)
                else:
                    lora_config = LoraConfig(
                        r=lora_r,
                        lora_alpha=lora_alpha_factor,
                        target_modules=lora_layers,
                        lora_dropout=0,
                        bias="none",
                    )
                    training_model = get_peft_model(model, lora_config)
                if use_fsdp_lora:
                    # PEFT LoRA adapters default to float32; base is bf16. FSDP requires uniform dtype per flat param.
                    training_model = training_model.to(torch.bfloat16)
                    training_model = _wrap_fsdp_full(training_model, local_rank)
                trainable_params = [p for p in training_model.parameters() if p.requires_grad]
                trainable_param_names = {name for name, p in training_model.named_parameters() if p.requires_grad}
                
                if lambda_l2 > 0:
                    lora_reference_params = {name: param.clone().detach() for name, param in training_model.named_parameters() if param.requires_grad}
            else:
                training_model = model
                trainable_params = list(training_model.parameters())
                trainable_param_names = {name for name, _ in training_model.named_parameters()}
                for param in trainable_params:
                    param.requires_grad = True
                
                if lambda_l2 > 0:
                    # For story 0, use original params; for story 1+, use previous story params
                    l2_reference_params = previous_story_params if previous_story_params is not None else original_params
                else:
                    l2_reference_params = None
                if _resume_ckpt_dir is not None:
                    _ckpt_path = os.path.join(_resume_ckpt_dir, "model_state.pt")
                    if is_main:
                        print(f"[Resume] Loading full model state from {_ckpt_path}", flush=True)
                    _resume_sd = torch.load(_ckpt_path, map_location="cpu")
                    _fsdp_reset_to_reference(training_model, _resume_sd)
                    del _resume_sd
                    if world_size > 1:
                        dist.barrier()
                    if is_main:
                        print(f"[Resume] Full model loaded (epoch {_resume_epoch})", flush=True)

            optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=0)

            actual_epochs = num_train_epochs

            if masked_ar and is_main and total_runs == 0 and story_idx == 0:
                _print_masked_ar_paper_fig3_example(
                    tokenizer,
                    train_device,
                    dataset_name=dataset_name,
                    paraphrases=paraphrases,
                    word_count_range=word_count_range,
                    max_token_length=max_token_length,
                    permutation_seed=seed,
                    start_index=start_index + story_idx,
                    masked_ar_t=masked_ar_t,
                    masked_ar_t_mode=masked_ar_t_mode,
                    masked_ar_t_range=masked_ar_t_range,
                    masked_ar_mask_id=masked_ar_mask_id,
                )

            _start_epoch = _resume_epoch + 1 if _resume_epoch >= 0 else 0
            for epoch in range(_start_epoch, num_train_epochs):
                if train_sampler is not None:
                    train_sampler.set_epoch(epoch)
                current_lr = compute_scheduled_lr(
                    epoch,
                    learning_rate,
                    lr_scheduler,
                    num_train_epochs,
                    lr_warmup_epochs,
                    lr_decay_start_epoch,
                    lr_min_ratio,
                )
                for param_group in optimizer.param_groups:
                    param_group["lr"] = current_lr
                if is_main:
                    print(f"Epoch {epoch} | Training | lr={current_lr:.3e}", flush=True)
                training_model.train()
                # Mean of per-batch training loss over this epoch (each batch is one forward; with batch_size=1, mean over paraphrase rows).
                epoch_loss_sum = 0.0
                epoch_batch_count = 0
                for batch_i, batch in enumerate(data_loader):
                    input_ids = batch["input_ids"].to(train_device)
                    labels = batch["labels"].to(train_device)
                    attention_mask = batch["attention_mask"].to(train_device)

                    if masked_ar:
                        mask_ratio = masked_ar_t
                        if masked_ar_t_mode == "sample":
                            lo, hi = masked_ar_t_range[0], masked_ar_t_range[1]
                            mask_ratio = lo + (hi - lo) * torch.rand(1, device=train_device).item()
                        input_ids_clean = input_ids.clone()
                        mar_mask = batch.get("maskable_positions")
                        if mar_mask is not None:
                            mar_mask = mar_mask.to(train_device)
                        input_ids, mar_stats = _masked_ar_apply(
                            input_ids,
                            labels,
                            attention_mask,
                            mask_ratio,
                            masked_ar_mask_id,
                            maskable=mar_mask,
                        )
                        # Log a subset of batches so Slurm logs stay readable but sampling is verifiable.
                        log_mar_line = is_main and (
                            (total_runs == 0 and story_idx == 0 and epoch == 0 and batch_i < 5)
                            or (batch_i == 0 and epoch > 0)
                            or (batch_i == 0 and story_idx > 0 and epoch == 0)
                        )
                        if log_mar_line:
                            print(
                                f"masked_AR | chunk={total_runs} story_idx={story_idx} epoch={epoch} batch={batch_i} | "
                                f"mode={masked_ar_t_mode} mask_ratio={mar_stats['mask_ratio']:.6f} | "
                                f"masked_tokens={mar_stats['n_masked']}/{mar_stats['n_maskable']} "
                                f"empirical_frac={mar_stats['empirical_mask_frac']:.4f} "
                                f"(expect ~{mar_stats['mask_ratio']:.4f} on large counts)"
                            )
                        if is_main and total_runs == 0 and story_idx == 0 and epoch == 0 and batch_i == 0:
                            mid = masked_ar_mask_id
                            try:
                                msk_repr = tokenizer.decode([mid], skip_special_tokens=False)
                            except Exception:
                                msk_repr = "?"
                            print(
                                f"masked_AR | diagnostic (first train batch, shuffled ConcatDataset row): mask_id={mid} decoded={msk_repr!r}"
                            )
                            row0 = 0
                            clean_ids = input_ids_clean[row0].tolist()
                            noisy_ids = input_ids[row0].tolist()
                            clean_txt = tokenizer.decode(clean_ids, skip_special_tokens=False)
                            noisy_txt = tokenizer.decode(noisy_ids, skip_special_tokens=False)
                            lim = 900
                            if MASKED_AR_PAPER_USER_SUFFIX.strip() not in clean_txt:
                                print(
                                    "masked_AR | note: first batch is not paper Fig. 3 passage recovery "
                                    "(e.g. aux short QA from ConcatDataset). See 'paper Fig. 3 example' block above for narrative masking."
                                )
                            print(
                                f"masked_AR | full sequence decode (trunc {lim} chars; CE on assistant passage only; noise on user passage):\n"
                                f"--- clean ---\n{clean_txt[:lim]}\n--- masked user passage (input_ids) ---\n{noisy_txt[:lim]}"
                            )

                    if embedding_training_batch:
                        _btitles = batch.get("titles", batch.get("title", []))
                        _embeds = torch.nn.functional.embedding(input_ids, _embed_w_frozen.to(device=train_device, dtype=torch.bfloat16)).clone()
                        for _bi, _bt in enumerate(_btitles):
                            _idx = torch.where(input_ids[_bi] == 128018)[0]
                            if len(_idx) > 0 and _bt in passage_embeddings:
                                _ev = torch.tensor(passage_embeddings[_bt], device=train_device, dtype=_embeds.dtype)
                                _use_clean = (embedding_clean_fraction > 0.0
                                              and random.random() < embedding_clean_fraction)
                                _eff_noise_std = embedding_noise_std
                                if not _use_clean and embedding_noise_std_max > embedding_noise_std:
                                    _eff_noise_std = random.uniform(embedding_noise_std, embedding_noise_std_max)
                                if not _use_clean and _eff_noise_std > 0.0:
                                    # Noise applied before padding so the zero-padded region
                                    # stays zero (matching inference-time layout).
                                    if embedding_noise_mean_shift > 0.0:
                                        _ev_unit = _ev / (_ev.norm() + 1e-9)
                                        _ev = _ev - embedding_noise_mean_shift * _ev_unit
                                    _ev = _ev + torch.randn(_ev.shape[0], device=train_device, dtype=_ev.dtype) * _eff_noise_std
                                _ev = torch.nn.functional.pad(_ev, (0, _embeds.shape[2] - _ev.shape[0]))
                                _embeds[_bi, _idx, :] = _ev
                        outputs = training_model(inputs_embeds=_embeds, labels=labels, use_cache=False, attention_mask=attention_mask, pad_token_id=None)
                    else:
                        outputs = training_model(input_ids=input_ids, labels=labels, use_cache=False, attention_mask=attention_mask, pad_token_id=None)
                    loss = outputs.loss

                    if lambda_l2 > 0:
                        if tuning_mode == "lora":
                            l2_loss = compute_l2_regularization(training_model, lora_reference_params, trainable_param_names)
                        elif l2_reference_params is not None:
                            l2_loss = compute_l2_regularization(training_model, l2_reference_params, trainable_param_names)
                        else:
                            l2_loss = 0.0
                        loss = loss + lambda_l2 * l2_loss
                    
                    if lambda_ewc > 0 and fisher is not None and ewc_reference_params is not None:
                        ewc_loss = compute_ewc_loss(training_model, fisher, ewc_reference_params, trainable_param_names)
                        loss = loss + lambda_ewc * ewc_loss

                    epoch_loss_sum += float(loss.detach().item())
                    epoch_batch_count += 1
                    loss = loss / gradient_accumulation_steps

                    loss.backward()
                    
                    if (batch_i + 1) % gradient_accumulation_steps == 0:
                        optimizer.step()
                        
                        if max_change_norm > 0:
                            if tuning_mode == "lora":
                                clamp_parameter_change(training_model, lora_reference_params, max_change_norm, trainable_param_names)
                            elif previous_story_params is not None:
                                clamp_parameter_change(training_model, previous_story_params, max_change_norm, trainable_param_names)
                        
                        optimizer.zero_grad()
                        if is_main:
                            print(
                                f"Epoch {epoch} | Step {(batch_i + 1) // gradient_accumulation_steps} | Loss {loss.item() * gradient_accumulation_steps:.4f}",
                                flush=True,
                            )
                    
                    if batch_i == len(data_loader) - 1 and (batch_i + 1) % gradient_accumulation_steps != 0:
                        optimizer.step()
                        
                        if max_change_norm > 0:
                            if tuning_mode == "lora":
                                clamp_parameter_change(training_model, lora_reference_params, max_change_norm, trainable_param_names)
                            elif previous_story_params is not None:
                                clamp_parameter_change(training_model, previous_story_params, max_change_norm, trainable_param_names)
                        
                        optimizer.zero_grad()
                        if is_main:
                            print(
                                f"Epoch {epoch} | Final step | Loss {loss.item() * gradient_accumulation_steps:.4f}",
                                flush=True,
                            )

                train_mean_loss = None
                if epoch_batch_count > 0:
                    train_mean_loss = epoch_loss_sum / epoch_batch_count
                if is_main and epoch_batch_count > 0:
                    print(
                        f"Epoch {epoch} | mean_loss={train_mean_loss:.4f} "
                        f"(mean over {epoch_batch_count} batches this epoch)",
                        flush=True,
                    )

                if epoch_sweep and (epoch == 0 or (epoch + 1) % epoch_eval_interval == 0 or epoch == num_train_epochs - 1):
                    if world_size > 1:
                        dist.barrier()
                    ev = run_evaluation(
                        model=training_model if tuning_mode == "full" else training_model,
                        tokenizer=tokenizer,
                        theme_recall_data_loader=theme_recall_data_loader,
                        question_recall_data_loader=question_recall_data_loader,
                        QA_data_loader=QA_data_loader,
                        data_loader=data_loader,
                        epoch=epoch,
                        start_index=start_index,
                        t=story_idx,
                        mmlu_evaluation=mmlu_evaluation,
                        wiki_ppl_evaluation=wiki_ppl_evaluation,
                        evaluate_QA=evaluate_QA,
                        evaluate_theme_recall=evaluate_theme_recall,
                        evaluate_question_reconstruction=evaluate_question_reconstruction,
                        no_of_stories=no_of_stories,
                        results=results if is_main else None,
                        output_filename=output_filename,
                        actual_epochs=epoch + 1,
                        gpt_judge_qa=gpt_judge_qa,
                        use_fsdp=use_fsdp,
                        is_main=is_main,
                        train_mean_loss=train_mean_loss,
                    )
                    if is_main:
                        results = ev
                    if embedding_training_batch and tuning_mode == "lora":
                        # Save LoRA adapter for post-training degradation eval
                        _ckpt_dir = os.path.join(ckpt_dir, f"adapter_epoch{epoch}")
                        if is_main:
                            os.makedirs(_ckpt_dir, exist_ok=True)
                        if world_size > 1:
                            dist.barrier()
                            from torch.distributed.fsdp import FullyShardedDataParallel as _FSDP_sv
                            with _FSDP_sv.summon_full_params(training_model, writeback=False):
                                if is_main:
                                    training_model.module.save_pretrained(_ckpt_dir)
                                # Barrier inside context: both ranks wait for disk I/O before exiting.
                                # Prevents rank 1 from racing ahead to the next FSDP collective
                                # while rank 0 is still writing the large (r=2048) adapter.
                                dist.barrier()
                        else:
                            training_model.save_pretrained(_ckpt_dir)
                        if is_main:
                            saved_adapter_epochs.append((epoch, _ckpt_dir))
                            print(f"Saved adapter epoch {epoch} → {_ckpt_dir}", flush=True)
                    if embedding_training_batch and tuning_mode == "full" and use_fsdp:
                        # Save full model checkpoint for preemption recovery (keeps only the latest).
                        # Use FULL_STATE_DICT + rank0_only so the all-gather completes before any
                        # disk write begins — avoids the corruption from summon_full_params +
                        # torch.save racing against NCCL communication.
                        # ckpt_dir (set via --ckpt_dir) may point to netscratch to avoid NFS quota.
                        from torch.distributed.fsdp import FullyShardedDataParallel as _FSDP_ft
                        from torch.distributed.fsdp import StateDictType, FullStateDictConfig
                        _full_ckpt_dir = os.path.join(ckpt_dir, f"checkpoint_epoch{epoch}")
                        if is_main:
                            os.makedirs(_full_ckpt_dir, exist_ok=True)
                        if world_size > 1:
                            dist.barrier()
                            _sdc = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
                            with _FSDP_ft.state_dict_type(training_model, StateDictType.FULL_STATE_DICT, _sdc):
                                _full_sd = training_model.state_dict()
                            # Save happens after context exit (all-gather complete, no NCCL in flight)
                            if is_main and _full_sd:
                                _save_path = os.path.join(_full_ckpt_dir, "model_state.pt")
                                _tmp_path = _save_path + ".tmp"
                                torch.save(_full_sd, _tmp_path)
                                os.replace(_tmp_path, _save_path)
                                del _full_sd
                            dist.barrier()
                        else:
                            _full_sd = {n: p.detach().cpu().clone() for n, p in training_model.named_parameters()}
                            _save_path = os.path.join(_full_ckpt_dir, "model_state.pt")
                            _tmp_path = _save_path + ".tmp"
                            torch.save(_full_sd, _tmp_path)
                            os.replace(_tmp_path, _save_path)
                            del _full_sd
                        if is_main:
                            import shutil as _shutil
                            for _old_d in os.listdir(ckpt_dir):
                                if _old_d.startswith("checkpoint_epoch") and _old_d != f"checkpoint_epoch{epoch}":
                                    _shutil.rmtree(os.path.join(ckpt_dir, _old_d), ignore_errors=True)
                            print(f"Saved full model checkpoint epoch {epoch} → {_full_ckpt_dir}", flush=True)
                    if embedding_training_batch and embedding_recall_data_loader is not None:
                        _skip_gen = config.get("recall_skip_generation", False)
                        if is_main:
                            print(f"Final | Embedding Recall eval (epoch {epoch}){' [token_acc only]' if _skip_gen else ''}", flush=True)
                        _emb_recall = _run_embedding_recall_eval(
                            training_model, tokenizer, embedding_recall_data_loader,
                            passage_embeddings, _embed_w_frozen,
                            torch.device(f"cuda:{local_rank}"), use_fsdp, is_main,
                            skip_generation=_skip_gen,
                        )
                        if is_main and _emb_recall:
                            # For perfect-recall stories (token_acc==1.0), assign GPT judge score 1.0 directly
                            for _ri, _er in enumerate(_emb_recall):
                                if _er.get("perfect_recall"):
                                    _emb_recall[_ri]["gpt_reconstruction"] = {"score": 1.0, "skipped": "perfect_token_acc"}
                            _imperfect = [_er for _er in _emb_recall if not _er.get("perfect_recall")]
                            if _imperfect and not _skip_gen:
                                _recon_ds = "wikipedia" if "wiki" in dataset_name else "character"
                                print(f"Final | Story embedding GPT reconstruction judge ({len(_imperfect)}/{len(_emb_recall)} imperfect stories)", flush=True)
                                _emb_recon_evals = recon_evaluate_batch(
                                    _imperfect, dataset=_recon_ds,
                                    passage_key="passage", generated_key="generated_answer", title_key="title",
                                    max_workers=int(os.environ.get("QA_EVAL_MAX_WORKERS", "5")),
                                    show_progress=bool(sys.stdout.isatty()),
                                )
                                _imp_idx = 0
                                for _ri, _er in enumerate(_emb_recall):
                                    if not _er.get("perfect_recall"):
                                        if _imp_idx < len(_emb_recon_evals) and _emb_recon_evals[_imp_idx] is not None:
                                            _emb_recall[_ri]["gpt_reconstruction"] = _emb_recon_evals[_imp_idx]
                                        _imp_idx += 1
                        if is_main and results is not None:
                            results.setdefault("embedding_recall_results", []).append(_emb_recall)
                            with open(output_filename, "w") as _f:
                                json.dump(results, _f, indent=4)
                    if embedding_training_batch and embedding_recall_data_loader is not None and question_embeddings:
                        if is_main:
                            print(f"Final | Question Embedding Recall eval (epoch {epoch}){' [token_acc only]' if _skip_gen else ''}", flush=True)
                        _q_recall = _run_question_embedding_recall_eval(
                            training_model, tokenizer, embedding_recall_data_loader,
                            question_embeddings, _embed_w_frozen,
                            torch.device(f"cuda:{local_rank}"), use_fsdp, is_main,
                            seed=epoch, skip_generation=_skip_gen,
                        )
                        if is_main and _q_recall:
                            for _ri, _qr in enumerate(_q_recall):
                                if _qr.get("perfect_recall"):
                                    _q_recall[_ri]["gpt_reconstruction"] = {"score": 1.0, "skipped": "perfect_token_acc"}
                            _q_imperfect = [_qr for _qr in _q_recall if not _qr.get("perfect_recall")]
                            if _q_imperfect and not _skip_gen:
                                _recon_ds = "wikipedia" if "wiki" in dataset_name else "character"
                                print(f"Final | Question embedding GPT reconstruction judge ({len(_q_imperfect)}/{len(_q_recall)} imperfect stories)", flush=True)
                                _q_recon_evals = recon_evaluate_batch(
                                    _q_imperfect, dataset=_recon_ds,
                                    passage_key="passage", generated_key="generated_answer", title_key="title",
                                    max_workers=int(os.environ.get("QA_EVAL_MAX_WORKERS", "5")),
                                    show_progress=bool(sys.stdout.isatty()),
                                )
                                _qi = 0
                                for _ri, _qr in enumerate(_q_recall):
                                    if not _qr.get("perfect_recall"):
                                        if _qi < len(_q_recon_evals) and _q_recon_evals[_qi] is not None:
                                            _q_recall[_ri]["gpt_reconstruction"] = _q_recon_evals[_qi]
                                        _qi += 1
                        if is_main and results is not None:
                            results.setdefault("question_embedding_recall_results", []).append(_q_recall)
                            with open(output_filename, "w") as _f:
                                json.dump(results, _f, indent=4)
                    if evaluate_direct_qa_with_embedding and question_embeddings and direct_qa_eval_loader is not None:
                        if is_main:
                            print(f"Final | Direct QA-with-embedding eval (epoch {epoch}, {len(direct_qa_eval_loader.dataset)} held-out items)", flush=True)
                        _dq_eval = _run_direct_qa_with_embedding_eval(
                            training_model, tokenizer, direct_qa_eval_loader,
                            question_embeddings, _embed_w_frozen,
                            torch.device(f"cuda:{local_rank}"), use_fsdp, is_main,
                        )
                        _dq_sft = None
                        if direct_qa_sft_eval_loader is not None:
                            _dq_sft = _run_direct_qa_with_embedding_eval(
                                training_model, tokenizer, direct_qa_sft_eval_loader,
                                question_embeddings, _embed_w_frozen,
                                torch.device(f"cuda:{local_rank}"), use_fsdp, is_main,
                            )
                        if is_main:
                            print(f"Direct QA judge: {len(_dq_eval)} held-out items", flush=True)
                            if _dq_eval:
                                _dq_scores = evaluate_qa_batch(
                                    _dq_eval, max_workers=int(os.environ.get("QA_EVAL_MAX_WORKERS", "5")),
                                    show_progress=bool(sys.stdout.isatty()),
                                )
                                for i, s in enumerate(_dq_scores):
                                    _dq_eval[i]["qa_score"] = s
                                _dq_summary = compute_summary_statistics(_dq_scores)
                                if _dq_summary.get("accuracy") is not None:
                                    print(
                                        f"Direct QA (held-out 950): accuracy={_dq_summary['accuracy']:.4f} "
                                        f"({_dq_summary['count_correct']}/{_dq_summary['num_evaluated']})",
                                        flush=True,
                                    )
                            else:
                                _dq_summary = None
                            _dq_sft_summary = None
                            if _dq_sft:
                                _dq_sft_scores = evaluate_qa_batch(
                                    _dq_sft, max_workers=int(os.environ.get("QA_EVAL_MAX_WORKERS", "5")),
                                    show_progress=bool(sys.stdout.isatty()),
                                )
                                for i, s in enumerate(_dq_sft_scores):
                                    _dq_sft[i]["qa_score"] = s
                                _dq_sft_summary = compute_summary_statistics(_dq_sft_scores)
                                if _dq_sft_summary.get("accuracy") is not None:
                                    print(
                                        f"Direct QA (SFT 50): accuracy={_dq_sft_summary['accuracy']:.4f} "
                                        f"({_dq_sft_summary['count_correct']}/{_dq_sft_summary['num_evaluated']})",
                                        flush=True,
                                    )
                            if results is not None:
                                results.setdefault("direct_qa_results", []).append(_dq_eval)
                                results.setdefault("direct_qa_summary", []).append(_dq_summary)
                                results.setdefault("direct_qa_sft_results", []).append(_dq_sft)
                                results.setdefault("direct_qa_sft_summary", []).append(_dq_sft_summary)
                                results.setdefault("direct_qa_sft_titles", _direct_qa_sft_titles)
                                with open(output_filename, "w") as _f:
                                    json.dump(results, _f, indent=4)
                    if world_size > 1:
                        dist.barrier()
                    # Early stop for multistory batch training (FSDP-safe: compute on rank 0, broadcast)
                    if early_stop and multistory_batch_training:
                        _should_stop_early = False
                        if is_main and results is not None:
                            if early_stop_q_emb:
                                _qr = results.get("question_embedding_recall_results", [])
                                if _qr:
                                    _valid = [r["perfect_recall"] for r in _qr[-1] if r.get("perfect_recall") is not None]
                                    avg_q_recall = sum(_valid) / len(_valid) if _valid else 0.0
                                    _should_stop_early = avg_q_recall >= early_stop_threshold
                                    print(f"Early stop check epoch {epoch}: avg q_emb recall = {avg_q_recall:.4f} (threshold {early_stop_threshold})", flush=True)
                            else:
                                _er = results.get("embedding_recall_results", [])
                                if _er:
                                    avg_recall = sum(r["perfect_recall"] for r in _er[-1]) / len(_er[-1])
                                    _should_stop_early = avg_recall >= early_stop_threshold
                                    print(f"Early stop check epoch {epoch}: avg story recall = {avg_recall:.4f} (threshold {early_stop_threshold})", flush=True)
                        if world_size > 1:
                            _stop_list = [_should_stop_early]
                            dist.broadcast_object_list(_stop_list, src=0)
                            _should_stop_early = _stop_list[0]
                        if _should_stop_early:
                            if is_main:
                                print(f"Early stopping (multistory): story recall >= {early_stop_threshold} at epoch {epoch}", flush=True)
                            actual_epochs = epoch + 1
                            break

                if early_stop and not multistory_batch_training:
                    recall_class = PromptRecallDatasetClass if prepend_title else ThemeRecallDatasetClass
                    perfect = check_perfect_recall(
                        training_model, tokenizer, dataset_name, start_index, story_idx,
                        word_count_range, max_token_length, old_dataset, recall_class,
                        permutation_seed=seed, prepend_title=prepend_title
                    )
                    if perfect:
                        actual_epochs = epoch + 1
                        if is_main:
                            print(f"Early stopping: perfect recall achieved at epoch {epoch}")
                        break

            story_actual_epochs.append(actual_epochs)
            
            if lambda_ewc > 0:
                if is_main:
                    print(f"Computing Fisher Information Matrix for story {story_idx}")
                current_fisher = compute_fisher_information(
                    training_model, 
                    data_loader, 
                    trainable_param_names, 
                    normalize=True
                )
                fisher = update_fisher_running_average(fisher, current_fisher, story_idx)
            
            if tuning_mode == "lora":
                if use_fsdp_lora:
                    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

                    with FSDP.summon_full_params(training_model, writeback=False):
                        model = training_model.module.merge_and_unload()
                    model = model.to(device=train_device, dtype=torch.bfloat16)
                    del training_model
                    torch.cuda.empty_cache()
                else:
                    model = training_model.merge_and_unload()
            
            if tuning_mode == "full" and lambda_l2 > 0:
                previous_story_params = {name: param.clone().detach() for name, param in model.named_parameters()}
            
            if lambda_ewc > 0:
                ewc_reference_params = {name: param.clone().detach() for name, param in model.named_parameters()}
        
        if not epoch_sweep:
            if world_size > 1:
                dist.barrier()
            ev = run_evaluation(
                model=model,
                tokenizer=tokenizer,
                theme_recall_data_loader=theme_recall_data_loader,
                question_recall_data_loader=question_recall_data_loader,
                QA_data_loader=QA_data_loader,
                data_loader=data_loader,
                epoch=num_train_epochs - 1,
                start_index=start_index,
                t=no_of_stories - 1,
                mmlu_evaluation=mmlu_evaluation,
                wiki_ppl_evaluation=wiki_ppl_evaluation,
                evaluate_QA=evaluate_QA,
                evaluate_theme_recall=evaluate_theme_recall,
                evaluate_question_reconstruction=evaluate_question_reconstruction,
                no_of_stories=no_of_stories,
                results=results if is_main else None,
                output_filename=output_filename,
                actual_epochs=actual_epochs,
                story_actual_epochs=story_actual_epochs,
                gpt_judge_qa=gpt_judge_qa,
                use_fsdp=use_fsdp,
                is_main=is_main,
            )
            if is_main:
                results = ev
            if embedding_training_batch and embedding_recall_data_loader is not None:
                if is_main:
                    print(f"Final | Embedding Recall eval (post-training)", flush=True)
                _emb_recall = _run_embedding_recall_eval(
                    model, tokenizer, embedding_recall_data_loader,
                    passage_embeddings, _embed_w_frozen,
                    torch.device(f"cuda:{local_rank}"), use_fsdp, is_main,
                )
                if is_main and results is not None:
                    results.setdefault("embedding_recall_results", []).append(_emb_recall)
                    with open(output_filename, "w") as _f:
                        json.dump(results, _f, indent=4)
            if world_size > 1:
                dist.barrier()

        if use_fsdp and tuning_mode == "full":
            _fsdp_reset_to_reference(model, ref_state_dict_cpu)
        elif use_fsdp_lora and tuning_mode == "lora" and ref_state_dict_cpu is not None:
            del model
            if is_main:
                print(
                    "Between-chunk reset: reloading base model from pre-PEFT CPU snapshot (full weight reset).",
                    flush=True,
                )
            model = _reload_base_causal_lm_from_cpu_ref(model_name, ref_state_dict_cpu, train_device)
        else:
            for name, param in model.named_parameters():
                param.data.copy_(original_params[name].to(param.device))
        
        torch.cuda.empty_cache()

    # --- Post-training degradation eval (rank 0 only, after all chunks) ---
    # Destroy the FSDP process group first so lm_eval runs on a single GPU without NCCL collectives.
    # Rank 1 exits immediately after destroy; rank 0 runs lm_eval then exits.
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()
    if is_main and embedding_training_batch and saved_adapter_epochs and results is not None:
        degrad_all = config.get("degradation_all_epochs", False)
        print(f"\nStarting post-training degradation eval for {len(saved_adapter_epochs)} checkpoint(s) "
              f"(all_epochs={degrad_all})...", flush=True)
        _run_post_training_degradation_eval(model_name, saved_adapter_epochs, results, output_filename,
                                            eval_all=degrad_all)


def _decode_generated_only(tokenizer, outputs: torch.Tensor, input_ids: torch.Tensor) -> list:
    """Decode only tokens produced after the prompt (avoids brittle string splits on chat markers)."""
    inp_len = min(input_ids.shape[1], outputs.shape[1])
    gen_ids = outputs[:, inp_len:]
    return tokenizer.batch_decode(gen_ids, skip_special_tokens=True)


def _fsdp_summon_for_generate(model, use_fsdp):
    """FSDP + HF/PEFT generate(): inner `generate` calls the base submodule and bypasses FSDP forward,
    so embedding weights stay sharded (RuntimeError: 'weight' must be 2-D). Materialize full params only
    for generate; writeback=False restores sharded state after the context (training is unaffected).
    Normal model(...) eval forwards do not use this — they go through FSDP."""
    if not use_fsdp:
        return nullcontext()
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    return FSDP.summon_full_params(model, writeback=False, recurse=True)


def _run_embedding_recall_eval(
    model, tokenizer, embedding_recall_data_loader, passage_embeddings, embed_w_frozen,
    eval_device, use_fsdp, is_main, skip_generation=False,
):
    """Inject Qwen passage embedding at token 128018, optionally generate story, then add
    teacher-forced metrics (token_accuracy, log_prob, ppl) via a single batched forward per batch.

    When skip_generation=True, perfect_recall is determined by token_accuracy == 1.0
    (teacher-forced), skipping the expensive autoregressive generation step.

    Teacher-forced: concatenate prompt embeds (with injected passage emb) + passage token embeds,
    run model(), extract logits at passage positions. All FSDP ranks participate in both generate()
    and model() calls; only rank 0 decodes / records results.
    """
    results = []
    if embedding_recall_data_loader is None:
        return results
    model.eval()
    _ew = embed_w_frozen.to(device=eval_device, dtype=torch.bfloat16)
    embed_dim = _ew.shape[1]

    for batch in embedding_recall_data_loader:
        with torch.no_grad():
            input_ids = batch["input_ids"].to(eval_device)
            attention_mask = batch["attention_mask"].to(eval_device)
            titles = batch.get("title", batch.get("titles", []))
            passages = batch.get("passage", batch.get("passages", []))
            batch_sz = input_ids.shape[0]

            # Build inputs_embeds with passage embedding injected at token 128018
            inputs_embeds = torch.nn.functional.embedding(input_ids, _ew).clone()
            for i, title in enumerate(titles):
                idx = torch.where(input_ids[i] == 128018)[0]
                if len(idx) > 0 and title in passage_embeddings:
                    emb = torch.tensor(passage_embeddings[title], device=eval_device, dtype=inputs_embeds.dtype)
                    emb = torch.nn.functional.pad(emb, (0, embed_dim - emb.shape[0]))
                    inputs_embeds[i, idx, :] = emb

            # Autoregressive generation (all ranks enter/exit summon together for FSDP)
            generated = None
            if not skip_generation:
                with _fsdp_summon_for_generate(model, use_fsdp):
                    outputs = model.generate(
                        inputs_embeds=inputs_embeds,
                        attention_mask=attention_mask,
                        max_new_tokens=256,
                        pad_token_id=tokenizer.eos_token_id,
                        do_sample=False,
                    )
                generated = tokenizer.batch_decode(outputs, skip_special_tokens=True) if is_main else None

            # Teacher-forced: build batched combined embeds (prompt + passage tokens), one forward
            passage_ids_list = [
                tokenizer(passages[i], return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(eval_device)
                for i in range(batch_sz)
            ]
            prompt_lens = [int(attention_mask[i].sum().item()) for i in range(batch_sz)]
            max_combined = max(prompt_lens[i] + passage_ids_list[i].shape[0] for i in range(batch_sz))

            combined_embeds = torch.zeros(batch_sz, max_combined, embed_dim,
                                          dtype=inputs_embeds.dtype, device=eval_device)
            combined_mask = torch.zeros(batch_sz, max_combined, dtype=torch.long, device=eval_device)
            for i in range(batch_sz):
                plen = passage_ids_list[i].shape[0]
                pl = prompt_lens[i]
                combined_embeds[i, :pl] = inputs_embeds[i, :pl]
                combined_embeds[i, pl:pl + plen] = torch.nn.functional.embedding(passage_ids_list[i], _ew)
                combined_mask[i, :pl + plen] = 1

            # Normal FSDP forward (all ranks participate via allgather)
            fwd_out = model(inputs_embeds=combined_embeds, attention_mask=combined_mask)

            if is_main:
                logits_batch = fwd_out.logits  # [batch_sz, max_combined, vocab]
                for i in range(batch_sz):
                    pids = passage_ids_list[i]
                    plen = pids.shape[0]
                    pl = prompt_lens[i]
                    rel_logits = logits_batch[i, pl - 1: pl + plen - 1]
                    log_probs = torch.nn.functional.log_softmax(rel_logits.float(), dim=-1)
                    token_lp = log_probs[torch.arange(plen, device=eval_device), pids]
                    avg_nll = -token_lp.mean().item()
                    ppl = math.exp(avg_nll)
                    token_acc = float((rel_logits.argmax(dim=-1) == pids).float().mean().item())
                    gen_i = generated[i] if generated is not None else ""
                    results.append({
                        "title": titles[i],
                        "passage": passages[i],
                        "generated_answer": gen_i,
                        "perfect_recall": token_acc >= 1.0 - 1e-6,
                        "token_accuracy": token_acc,
                        "log_prob": float(token_lp.sum().item()),
                        "ppl": float(ppl),
                        "passage_length": int(plen),
                    })
    return results


def _run_question_embedding_recall_eval(
    model, tokenizer, embedding_recall_data_loader, question_embeddings, embed_w_frozen,
    eval_device, use_fsdp, is_main, seed=None, skip_generation=False,
):
    """Generation + teacher-forced recall using one randomly-sampled question embedding per story.

    Randomly samples 1 question (out of up to 10) per story, injects that question embedding at
    token 128018, generates a response (perfect_recall), then runs a teacher-forced forward for
    token-level metrics. All FSDP ranks participate in both generate() and model(); only rank 0
    records results. Returns one result dict per story.
    """
    results = []
    if embedding_recall_data_loader is None or not question_embeddings:
        return results
    model.eval()
    _ew = embed_w_frozen.to(device=eval_device, dtype=torch.bfloat16)
    embed_dim = _ew.shape[1]
    rng = random.Random(seed)

    for batch in embedding_recall_data_loader:
        with torch.no_grad():
            input_ids = batch["input_ids"].to(eval_device)
            attention_mask = batch["attention_mask"].to(eval_device)
            titles = batch.get("title", batch.get("titles", []))
            passages = batch.get("passage", batch.get("passages", []))
            batch_sz = input_ids.shape[0]

            base_embeds = torch.nn.functional.embedding(input_ids, _ew)
            q_inputs_embeds = base_embeds.clone()

            # Randomly sample 1 question per story and inject its embedding
            chosen_q_idx = []
            for i, title in enumerate(titles):
                q_embs = question_embeddings.get(title, [])
                if q_embs:
                    q_idx = rng.randint(0, len(q_embs) - 1)
                    chosen_q_idx.append(q_idx)
                    idx = torch.where(input_ids[i] == 128018)[0]
                    if len(idx) > 0:
                        emb = torch.tensor(q_embs[q_idx], device=eval_device, dtype=q_inputs_embeds.dtype)
                        emb = torch.nn.functional.pad(emb, (0, embed_dim - emb.shape[0]))
                        q_inputs_embeds[i, idx, :] = emb
                else:
                    chosen_q_idx.append(None)

            # Autoregressive generation — all FSDP ranks enter/exit summon together
            generated = None
            if not skip_generation:
                with _fsdp_summon_for_generate(model, use_fsdp):
                    outputs = model.generate(
                        inputs_embeds=q_inputs_embeds,
                        attention_mask=attention_mask,
                        max_new_tokens=256,
                        pad_token_id=tokenizer.eos_token_id,
                        do_sample=False,
                    )
                generated = tokenizer.batch_decode(outputs, skip_special_tokens=True) if is_main else None

            # Teacher-forced forward: prompt embeds (question-injected) + passage token embeds
            passage_ids_list = [
                tokenizer(passages[i], return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(eval_device)
                for i in range(batch_sz)
            ]
            prompt_lens = [int(attention_mask[i].sum().item()) for i in range(batch_sz)]
            max_combined = max(prompt_lens[i] + passage_ids_list[i].shape[0] for i in range(batch_sz))

            combined_embeds = torch.zeros(batch_sz, max_combined, embed_dim,
                                          dtype=q_inputs_embeds.dtype, device=eval_device)
            combined_mask = torch.zeros(batch_sz, max_combined, dtype=torch.long, device=eval_device)
            for i in range(batch_sz):
                plen = passage_ids_list[i].shape[0]
                pl = prompt_lens[i]
                combined_embeds[i, :pl] = q_inputs_embeds[i, :pl]
                combined_embeds[i, pl:pl + plen] = torch.nn.functional.embedding(passage_ids_list[i], _ew)
                combined_mask[i, :pl + plen] = 1

            fwd_out = model(inputs_embeds=combined_embeds, attention_mask=combined_mask)

            if is_main:
                logits_batch = fwd_out.logits
                for i in range(batch_sz):
                    pids = passage_ids_list[i]
                    plen = pids.shape[0]
                    pl = prompt_lens[i]
                    rel_logits = logits_batch[i, pl - 1: pl + plen - 1]
                    log_probs = torch.nn.functional.log_softmax(rel_logits.float(), dim=-1)
                    token_lp = log_probs[torch.arange(plen, device=eval_device), pids]
                    avg_nll = -token_lp.mean().item()
                    token_acc = float((rel_logits.argmax(dim=-1) == pids).float().mean().item())
                    gen_i = generated[i] if generated is not None else ""
                    results.append({
                        "title": titles[i],
                        "passage": passages[i],
                        "q_idx": chosen_q_idx[i],
                        "generated_answer": gen_i,
                        "perfect_recall": token_acc >= 1.0 - 1e-6 if chosen_q_idx[i] is not None else None,
                        "token_accuracy": token_acc,
                        "log_prob": float(token_lp.sum().item()),
                        "ppl": float(math.exp(avg_nll)),
                        "passage_length": int(plen),
                    })
    return results


def _run_direct_qa_with_embedding_eval(
    model, tokenizer, direct_qa_loader, question_embeddings, embed_w_frozen,
    eval_device, use_fsdp, is_main, max_new_tokens=64,
):
    """Inject the question embedding at <|reserved_special_token_10|> (token 128018), generate a
    brief answer with the QA prompt, return one result dict per (title, q_idx) sample suitable for
    GPT judging via evaluate_qa_batch."""
    results = []
    if direct_qa_loader is None or not question_embeddings:
        return results
    model.eval()
    _ew = embed_w_frozen.to(device=eval_device, dtype=torch.bfloat16)
    embed_dim = _ew.shape[1]

    for batch in direct_qa_loader:
        with torch.no_grad():
            input_ids = batch["input_ids"].to(eval_device)
            attention_mask = batch["attention_mask"].to(eval_device)
            titles = batch["title"]
            q_idx_list = batch["q_idx"]
            questions = batch["question"]
            answers = batch["answer"]
            batch_sz = input_ids.shape[0]

            base_embeds = torch.nn.functional.embedding(input_ids, _ew)
            inputs_embeds = base_embeds.clone()

            for i, title in enumerate(titles):
                q_idx = q_idx_list[i]
                q_embs = question_embeddings.get(title, [])
                if q_embs and q_idx is not None and 0 <= q_idx < len(q_embs):
                    idx = torch.where(input_ids[i] == 128018)[0]
                    if len(idx) > 0:
                        emb = torch.tensor(q_embs[q_idx], device=eval_device, dtype=inputs_embeds.dtype)
                        emb = torch.nn.functional.pad(emb, (0, embed_dim - emb.shape[0]))
                        inputs_embeds[i, idx, :] = emb

            with _fsdp_summon_for_generate(model, use_fsdp):
                outputs = model.generate(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.eos_token_id,
                    do_sample=False,
                )
            generated = tokenizer.batch_decode(outputs, skip_special_tokens=True) if is_main else None

            if is_main:
                for i in range(batch_sz):
                    results.append({
                        "title": titles[i],
                        "passage": "",
                        "question": questions[i],
                        "answer": answers[i],
                        "q_idx": q_idx_list[i],
                        "generated_answer": generated[i],
                    })
    return results


def _run_benchmarks_degradation(model, tokenizer):
    """Run ARC, Winogrande, HellaSwag, MMLU, IFEval, Wikitext PPL on a loaded model.

    Mirrors experiments4/CL/eval_degradation_checkpoint.py. Called on rank 0 only after
    dist.destroy_process_group(), so no FSDP collectives are in flight.
    """
    # transformers 5.x removed AutoModelForVision2Seq; lm_eval 0.4.x asserts against it at runtime.
    # Stub it out so the assert passes — the stub is never instantiated for text-only tasks.
    import transformers as _tf_compat
    if not hasattr(_tf_compat, 'AutoModelForVision2Seq'):
        _tf_compat.AutoModelForVision2Seq = type('AutoModelForVision2Seq', (), {})
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    BENCHMARKS_DEG = [
        ("arc_challenge", None, 16),
        ("winogrande", None, 16),
        ("hellaswag", 500, 16),
        ("mmlu", 500, 16),
        ("wikitext", None, 1),
    ]
    PRIMARY_METRICS_DEG = {
        "arc_challenge": "acc_norm,none",
        "winogrande": "acc,none",
        "hellaswag": "acc_norm,none",
        "mmlu": "acc,none",
        "wikitext": "word_perplexity,none",
    }
    scores = {}
    for task_name, limit, batch_size in BENCHMARKS_DEG:
        t0 = time.time()
        try:
            lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size, max_length=8000)
            result = lm_eval.simple_evaluate(
                model=lm,
                tasks=[task_name],
                limit=limit,
                batch_size=batch_size,
                num_fewshot=0,
                apply_chat_template=False,
            )
            task_results = result["results"].get(task_name, {})
            primary_key = PRIMARY_METRICS_DEG.get(task_name)
            primary = task_results.get(primary_key)
            if primary is None and task_results:
                primary = next((v for v in task_results.values() if isinstance(v, (int, float))), None)
            scores[task_name] = {
                "primary_metric": primary,
                "primary_key": primary_key,
                "all_metrics": {k: v for k, v in task_results.items() if not k.startswith("alias")},
                "eval_seconds": round(time.time() - t0, 1),
                "limit": limit,
            }
            val = f"{primary:.4f}" if primary is not None else "NONE"
            print(f"  {task_name}: {val} ({time.time() - t0:.0f}s)", flush=True)
        except Exception as e:
            print(f"  WARNING: {task_name} failed: {e}", flush=True)
            scores[task_name] = {
                "primary_metric": None,
                "primary_key": PRIMARY_METRICS_DEG.get(task_name),
                "all_metrics": {},
                "eval_seconds": round(time.time() - t0, 1),
                "limit": limit,
                "error": str(e),
            }
    return scores


def _run_post_training_degradation_eval(model_name, saved_adapter_epochs, results, output_filename,
                                         eval_all=False):
    """After training: load checkpoints and run degradation benchmarks.

    Called on rank 0 only after dist.destroy_process_group(). Appends results["degradation_eval_results"]
    and rewrites the JSON. Skips missing checkpoint dirs gracefully.

    eval_all=False (default): only best checkpoint by question_embedding_recall.
    eval_all=True: all saved adapter epochs.
    """
    from peft import PeftModel

    if not eval_all:
        # Pick the best checkpoint by question embedding recall (fraction of stories with perfect_recall).
        qer = results.get("question_embedding_recall_results", [])
        eval_epochs = results.get("epoch", [])
        best_epoch_idx, best_frac = None, -1.0
        for i, ep_stories in enumerate(qer):
            if not ep_stories:
                continue
            frac = sum(1 for s in ep_stories if s.get("perfect_recall", False)) / len(ep_stories)
            if frac > best_frac:
                best_frac = frac
                best_epoch_idx = i
        if best_epoch_idx is not None and best_epoch_idx < len(eval_epochs):
            best_epoch = eval_epochs[best_epoch_idx]
            saved_adapter_epochs = [(ep, d) for ep, d in saved_adapter_epochs if ep == best_epoch]
            print(f"\nDegradation eval: running on best checkpoint only — epoch {best_epoch} "
                  f"(q_emb_recall={best_frac:.3f})", flush=True)
        else:
            saved_adapter_epochs = saved_adapter_epochs[-1:] if saved_adapter_epochs else []
            print(f"\nDegradation eval: no recall data found, using last checkpoint.", flush=True)
    else:
        print(f"\nDegradation eval: running on ALL {len(saved_adapter_epochs)} saved checkpoints.", flush=True)

    degradation_eval_results = {}
    for epoch, ckpt_dir in saved_adapter_epochs:
        print(f"\n=== Degradation eval: epoch {epoch} adapter ({ckpt_dir}) ===", flush=True)
        if not os.path.exists(ckpt_dir):
            print(f"  Skipping: adapter dir not found.", flush=True)
            continue
        t0 = time.time()
        try:
            base = AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=torch.bfloat16, device_map="auto", use_safetensors=True,
            )
            tok = AutoTokenizer.from_pretrained(model_name)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            peft_model = PeftModel.from_pretrained(base, ckpt_dir)
            merged = peft_model.merge_and_unload()
            scores = _run_benchmarks_degradation(merged, tok)
            degradation_eval_results[f"epoch_{epoch}"] = {
                "epoch": epoch,
                "adapter_dir": ckpt_dir,
                "load_seconds": round(time.time() - t0, 1),
                "scores": scores,
            }
            del base, peft_model, merged, tok
            torch.cuda.empty_cache()
            gc.collect()
        except Exception as e:
            print(f"  ERROR: epoch {epoch}: {e}", flush=True)
            degradation_eval_results[f"epoch_{epoch}"] = {"epoch": epoch, "error": str(e)}

    results["degradation_eval_results"] = degradation_eval_results
    with open(output_filename, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\nDegradation eval complete. Results saved to {output_filename}", flush=True)


def run_evaluation(model, tokenizer, theme_recall_data_loader, QA_data_loader, data_loader,
                   epoch, start_index, t, mmlu_evaluation, wiki_ppl_evaluation, evaluate_QA,
                   evaluate_theme_recall, no_of_stories, results, output_filename, 
                   actual_epochs=None, story_actual_epochs=None, gpt_judge_qa=True,
                   use_fsdp=False, is_main=True, train_mean_loss=None,
                   question_recall_data_loader=None, evaluate_question_reconstruction=False):
    """Run evaluation and save results. With FSDP, all ranks must run model forward; only rank 0 saves JSON.

    Use normal FSDP forward for model(...). For model.generate(), PEFT routes to get_base_model().generate()
    which bypasses FSDP — wrap generate in summon_full_params(writeback=False) via _fsdp_summon_for_generate.
    """
    if use_fsdp and (mmlu_evaluation or wiki_ppl_evaluation):
        raise RuntimeError(
            "MMLU/wiki PPL evaluation is not wired for multi-GPU FSDP (omit --mmlu_evaluation / --wiki_ppl_evaluation)."
        )

    model.eval()
    eval_device = torch.device(f"cuda:{torch.cuda.current_device()}")

    if is_main:
        print(f"Evaluation after epoch {epoch}, story {t}", flush=True)
        if train_mean_loss is not None:
            print(f"Final | Training mean loss (this epoch): {train_mean_loss:.4f}", flush=True)
        else:
            print(f"Final | Loss evaluation", flush=True)

    avg_loss = 0.0

    QA_results = []
    theme_recall_results = []
    question_recall_results = []

    if evaluate_QA and QA_data_loader is not None:
        if is_main:
            print(f"Final | QA", flush=True)
        for batch in QA_data_loader:
            with torch.no_grad():
                input_ids = batch["input_ids"].to(eval_device)
                attention_mask = batch["attention_mask"].to(eval_device)
                with _fsdp_summon_for_generate(model, use_fsdp):
                    outputs = model.generate(
                        input_ids,
                        attention_mask=attention_mask,
                        max_new_tokens=256,
                        pad_token_id=tokenizer.eos_token_id,
                        do_sample=False
                    )

                generated_answer = _decode_generated_only(tokenizer, outputs, input_ids)

                for title, passage, question, answer, gen in zip(batch["title"], batch["passage"], batch["question"], batch["answer"], generated_answer):
                    QA_results.append({
                        "title": title,
                        "passage": passage,
                        "question": question,
                        "answer": answer,
                        "generated_answer": gen
                    })
                    if is_main:
                        idx = len(QA_results)
                        print(f"--- QA eval item {idx} ---")
                        print(f"question: {question}")
                        print(f"reference_answer: {answer}")
                        print(f"generated_answer: {gen}")

    if evaluate_theme_recall and theme_recall_data_loader is not None:
        if is_main:
            print(f"Final | Theme Recall (with PPL, Prob, and Token-Level Accuracy)")
        for batch in theme_recall_data_loader:
            with torch.no_grad():
                input_ids = batch["input_ids"].to(eval_device)
                attention_mask = batch["attention_mask"].to(eval_device)
                with _fsdp_summon_for_generate(model, use_fsdp):
                    outputs = model.generate(
                        input_ids,
                        attention_mask=attention_mask,
                        max_new_tokens=256,
                        pad_token_id=tokenizer.eos_token_id,
                        do_sample=False,
                    )

                generated_answers = _decode_generated_only(tokenizer, outputs, input_ids)

                for i in range(len(batch["title"])):
                    title = batch["title"][i]
                    passage = batch["passage"][i]
                    generated_answer = generated_answers[i]

                    prompt_ids = batch["input_ids"][i].to(eval_device)
                    prompt_mask = batch["attention_mask"][i].to(eval_device)
                    prompt_ids = prompt_ids[prompt_mask.bool()]

                    passage_ids = tokenizer(passage, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(eval_device)

                    full_ids = torch.cat([prompt_ids, passage_ids], dim=0).unsqueeze(0)
                    full_mask = torch.ones_like(full_ids)

                    forward_outputs = model(input_ids=full_ids, attention_mask=full_mask)
                    logits = forward_outputs.logits[0]

                    prompt_len = prompt_ids.shape[0]
                    passage_len = passage_ids.shape[0]

                    relevant_logits = logits[prompt_len - 1 : prompt_len + passage_len - 1]

                    log_probs = torch.nn.functional.log_softmax(relevant_logits.float(), dim=-1)
                    token_log_probs = log_probs[torch.arange(passage_len, device=passage_ids.device), passage_ids]
                    avg_nll = -token_log_probs.mean().item()
                    ppl = math.exp(avg_nll)

                    total_log_prob = token_log_probs.sum().item()

                    predicted_tokens = relevant_logits.argmax(dim=-1)
                    correct = (predicted_tokens == passage_ids).float()
                    token_accuracy = correct.mean().item()

                    theme_recall_results.append({
                        "title": title,
                        "passage": passage,
                        "generated_answer": generated_answer,
                        "perfect_recall": passage == generated_answer,
                        "ppl": ppl,
                        "log_prob": total_log_prob,
                        "passage_length": int(passage_len),
                        "token_accuracy": token_accuracy,
                        "num_correct_tokens": int(correct.sum().item()),
                        "total_tokens": int(passage_len),
                    })

    if evaluate_question_reconstruction and question_recall_data_loader is not None:
        if is_main:
            print(f"Final | Question-triggered reconstruction (PPL, Prob, Token-Level Accuracy)")
        for batch in question_recall_data_loader:
            with torch.no_grad():
                input_ids = batch["input_ids"].to(eval_device)
                attention_mask = batch["attention_mask"].to(eval_device)
                with _fsdp_summon_for_generate(model, use_fsdp):
                    outputs = model.generate(
                        input_ids,
                        attention_mask=attention_mask,
                        max_new_tokens=256,
                        pad_token_id=tokenizer.eos_token_id,
                        do_sample=False,
                    )

                generated_answers = _decode_generated_only(tokenizer, outputs, input_ids)

                for i in range(len(batch["title"])):
                    title = batch["title"][i]
                    passage = batch["passage"][i]
                    question = batch["question"][i]
                    generated_answer = generated_answers[i]

                    prompt_ids = batch["input_ids"][i].to(eval_device)
                    prompt_mask = batch["attention_mask"][i].to(eval_device)
                    prompt_ids = prompt_ids[prompt_mask.bool()]

                    passage_ids = tokenizer(passage, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(eval_device)

                    full_ids = torch.cat([prompt_ids, passage_ids], dim=0).unsqueeze(0)
                    full_mask = torch.ones_like(full_ids)

                    forward_outputs = model(input_ids=full_ids, attention_mask=full_mask)
                    logits = forward_outputs.logits[0]

                    prompt_len = prompt_ids.shape[0]
                    passage_len = passage_ids.shape[0]

                    relevant_logits = logits[prompt_len - 1 : prompt_len + passage_len - 1]

                    log_probs = torch.nn.functional.log_softmax(relevant_logits.float(), dim=-1)
                    token_log_probs = log_probs[torch.arange(passage_len, device=passage_ids.device), passage_ids]
                    avg_nll = -token_log_probs.mean().item()
                    ppl = math.exp(avg_nll)

                    total_log_prob = token_log_probs.sum().item()

                    predicted_tokens = relevant_logits.argmax(dim=-1)
                    correct = (predicted_tokens == passage_ids).float()
                    token_accuracy = correct.mean().item()

                    question_recall_results.append({
                        "title": title,
                        "passage": passage,
                        "question": question,
                        "generated_answer": generated_answer,
                        "perfect_recall": passage == generated_answer,
                        "ppl": ppl,
                        "log_prob": total_log_prob,
                        "passage_length": int(passage_len),
                        "token_accuracy": token_accuracy,
                        "num_correct_tokens": int(correct.sum().item()),
                        "total_tokens": int(passage_len),
                    })

    story_metrics = []
    for i, item in enumerate(theme_recall_results):
        story_epochs = story_actual_epochs[i] if story_actual_epochs is not None and i < len(story_actual_epochs) else None
        item["actual_epochs"] = story_epochs
        story_metrics.append({
            "title": item["title"],
            "actual_epochs": story_epochs,
            "perfect_recall": item["perfect_recall"],
            "ppl": item["ppl"],
            "log_prob": item["log_prob"],
            "passage_length": item["passage_length"],
            "token_accuracy": item["token_accuracy"],
            "num_correct_tokens": item["num_correct_tokens"],
            "total_tokens": item["total_tokens"],
        })
    if not theme_recall_results and question_recall_results:
        for i, item in enumerate(question_recall_results):
            story_epochs = story_actual_epochs[i] if story_actual_epochs is not None and i < len(story_actual_epochs) else None
            item["actual_epochs"] = story_epochs
            story_metrics.append({
                "title": item["title"],
                "actual_epochs": story_epochs,
                "perfect_recall": item["perfect_recall"],
                "ppl": item["ppl"],
                "log_prob": item["log_prob"],
                "passage_length": item["passage_length"],
                "token_accuracy": item["token_accuracy"],
                "num_correct_tokens": item["num_correct_tokens"],
                "total_tokens": item["total_tokens"],
            })

    if mmlu_evaluation and (start_index / no_of_stories) < 20:
        if is_main:
            print(f"Final | MMLU")
        mmlu_results = MMLU_Full_evaluation(model, tokenizer, step=epoch)
    else:
        mmlu_results = None

    if wiki_ppl_evaluation and (start_index / no_of_stories) < 20:
        if is_main:
            print(f"Final | Wiki PPL")
        wiki_ppl_results = wiki_ppl(model, tokenizer)
    else:
        wiki_ppl_results = None

    qa_judge_summary = None
    if evaluate_QA and gpt_judge_qa and QA_results and is_main:
        print(
            f"Final | QA judge on {len(QA_results)} QA items",
            flush=True,
        )
        # TTY: progress bar; non-interactive (Slurm file): quiet lines to avoid tqdm noise
        scores = evaluate_qa_batch(
            QA_results,
            max_workers=int(os.environ.get("QA_EVAL_MAX_WORKERS", "5")),
            show_progress=bool(sys.stdout.isatty()),
        )
        for i, s in enumerate(scores):
            QA_results[i]["qa_score"] = s
        qa_judge_summary = compute_summary_statistics(scores)
        if qa_judge_summary.get("accuracy") is not None:
            print(
                f"QA eval: accuracy={qa_judge_summary['accuracy']:.4f} "
                f"({qa_judge_summary['count_correct']}/{qa_judge_summary['num_evaluated']})",
                flush=True,
            )

    if is_main and results is not None:
        results["start_index"].append(start_index)
        results["epoch"].append(epoch)
        results["loss"].append(train_mean_loss if train_mean_loss is not None else avg_loss)
        results["QA_results"].append(QA_results)
        results["theme_recall_results"].append(theme_recall_results)
        results.setdefault("question_recall_results", [])
        results["question_recall_results"].append(question_recall_results)
        results["story_metrics"].append(story_metrics)
        results["wiki_ppl_results"].append(wiki_ppl_results)
        results["mmlu_results"].append(mmlu_results)
        results["t"].append(t)
        results["actual_epochs"].append(actual_epochs)
        results.setdefault("qa_judge_summary", [])
        results["qa_judge_summary"].append(qa_judge_summary)

        print(f"Final | Save result to {output_filename}", flush=True)

        with open(output_filename, 'w') as f:
            json.dump(results, f, indent=4)

        return results

    return None

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Continual Learning fine-tuning experiment')
    parser.add_argument('--tuning_mode', type=str, default='lora', choices=['lora', 'full'], 
                        help='Tuning mode: "lora" for LoRA adapters, "full" for full parameter tuning')
    parser.add_argument('--num_lora_layers', type=int, default=1, help='Number of LoRA layers')
    parser.add_argument('--lora_indices', type=str, default='10', 
                        help='Comma-separated layer indices for LoRA (e.g., "10,15,20") or "auto" for evenly spaced')
    parser.add_argument('--lora_target_modules', type=str, default='mlp.down_proj', 
                        help='Comma-separated target modules for LoRA (e.g., "mlp.down_proj,mlp.up_proj")')
    parser.add_argument('--lora_r', type=int, default=4, help='LoRA rank')
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    parser.add_argument('--lambda_l2', type=float, default=0.0, 
                        help='L2 regularization lambda. For LoRA: regularizes LoRA weights. For full: regularizes against previous story weights')
    parser.add_argument('--lambda_ewc', type=float, default=0.0, 
                        help='EWC (Elastic Weight Consolidation) regularization lambda. Uses Fisher Information Matrix to weight parameter importance')
    parser.add_argument('--max_change_norm', type=float, default=0.0, 
                        help='Maximum allowed norm for parameter change (0 to disable clamping)')
    parser.add_argument('--epoch_sweep', action='store_true', default=False, 
                        help='Enable epoch sweep: evaluate after each epoch. If off, only evaluate after finishing all stories in a chunk')
    parser.add_argument('--epoch_eval_interval', type=int, default=1, 
                        help='When epoch_sweep is on, run evaluation every N epochs (default: 1, i.e., every epoch)')
    parser.add_argument('--dataset_name', type=str, default="wiki", help='Dataset name')
    parser.add_argument('--no_of_stories', type=int, default=1, help='Number of stories per chunk')
    parser.add_argument('--word_count_range', type=int, nargs=2, default=[40, 50], help='Word count range')
    parser.add_argument('--max_token_length', type=int, default=100, help='Maximum token length')
    parser.add_argument('--learning_rate', type=float, default=2e-4, help='Learning rate')
    parser.add_argument(
        '--lr_scheduler',
        type=str,
        default='constant',
        choices=['constant', 'warmup_hold_cosine'],
        help='constant: fixed LR. warmup_hold_cosine: linear warmup, then hold peak until lr_decay_start_epoch (1-based), then cosine decay to lr_min_ratio*base.',
    )
    parser.add_argument(
        '--lr_warmup_epochs',
        type=int,
        default=2,
        help='For warmup_hold_cosine: first N epochs (0..N-1) linearly ramp LR from 0 to --learning_rate.',
    )
    parser.add_argument(
        '--lr_decay_start_epoch',
        type=int,
        default=9,
        help='For warmup_hold_cosine: 1-based epoch index when cosine decay begins (peak LR through epoch decay_start_epoch-1).',
    )
    parser.add_argument(
        '--lr_min_ratio',
        type=float,
        default=0.1,
        help='For warmup_hold_cosine: minimum LR as a fraction of --learning_rate at end of schedule.',
    )
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1, help='Gradient accumulation steps')
    parser.add_argument(
        '--batch_size',
        type=int,
        default=10,
        help=(
            'Global training batch size. With multi-GPU LoRA (torchrun + FSDP), must be divisible by '
            'WORLD_SIZE; each rank uses batch_size/WORLD_SIZE so optimization matches a single GPU '
            'run with this global batch size.'
        ),
    )
    parser.add_argument('--num_train_epochs', type=int, default=15, help='Number of training epochs')
    parser.add_argument('--model_name', type=str, default='meta-llama/Meta-Llama-3.1-8B-Instruct', help='Model name')
    parser.add_argument('--old_dataset', action='store_true', default=False, help='Use old dataset')
    parser.add_argument('--use_theme', action='store_true', default=False, help='Use theme')
    parser.add_argument('--early_stop_threshold', type=float, default=0.995, help='Q recall similarity threshold for early stopping')
    parser.add_argument('--patience', type=int, default=5, help='Number of epochs to wait before early stopping')
    parser.add_argument('--shuffle_prompts', action='store_true', default=False, help='Shuffle prompts')
    parser.add_argument('--paraphrases', action='store_true', default=False, help='Use paraphrases')
    parser.add_argument('--lora_alpha_factor', type=int, default=32, help='LoRA alpha factor')
    parser.add_argument('--output_dir', type=str, default="./output/", help='Output directory')
    parser.add_argument('--ckpt_dir', type=str, default="", help='Directory for full-model checkpoints (default: same as output_dir). Use netscratch to avoid NFS quota issues.')
    parser.add_argument('--total_stories', type=int, default=1000, help='Total number of stories in dataset')
    parser.add_argument('--mmlu_evaluation', action='store_true', default=False, help='Use MMLU evaluation')
    parser.add_argument('--wiki_ppl_evaluation', action='store_true', default=False, help='Use Wiki PPL evaluation')
    parser.add_argument('--evaluate_QA', action='store_true', default=False, help='Evaluate QA')
    parser.add_argument('--early_stop', action='store_true', default=False, help='Enable early stopping when perfect recall is achieved')
    parser.add_argument('--early_stop_q_emb', action='store_true', default=False, help='When --early_stop is set, stop on question embedding recall instead of story recall')
    parser.add_argument('--degradation_all_epochs', action='store_true', default=False, help='Run degradation benchmarks on ALL saved adapter epochs, not just the best')
    parser.add_argument('--recall_skip_generation', action='store_true', default=False, help='Use token_accuracy==1.0 as perfect_recall criterion instead of exact string match; skips autoregressive generation and GPT judge during eval')
    parser.add_argument('--evaluate_theme_recall', action='store_true', default=False, help='Evaluate theme recall')
    parser.add_argument(
        '--evaluate_question_reconstruction',
        action='store_true',
        default=False,
        help='Question-triggered full passage reconstruction (Dataset_question_recall*); same eval cadence as theme recall.',
    )
    parser.add_argument('--system_prompt', action='store_true', default=False, help='Use special system prompt (newcharacter dataset variants)')
    parser.add_argument('--prepend_title', action='store_true', default=False, help='Use prepend_title training/recall format instead of random_prompts/theme_recall')
    parser.add_argument('--qa_title_context', action='store_true', default=False, help='Use QA format with title context (adds "Based on what you learned about [title]:" to questions)')
    parser.add_argument('--no_gpt_judge', action='store_true', default=False, help='Skip qa_eval LLM judging (faster; no qa_score / qa_judge_summary in JSON)')
    parser.add_argument(
        '--general_QA',
        action='store_true',
        default=False,
        help='Append 5 fixed general-knowledge short-answer QA SFT examples to training data (same format as character QA eval; ConcatDataset).',
    )
    parser.add_argument(
        '--train_other_QA',
        action='store_true',
        default=False,
        help='Legacy alias for --single_train_other_QA (one fixed auxiliary story, story_id=1100).',
    )
    parser.add_argument(
        '--single_train_other_QA',
        action='store_true',
        default=False,
        help=(
            'Append paraphrases + QA SFT from one fixed Elias auxiliary story (story_id=1100). '
            'Allowed with character_new or wiki. Mutually exclusive with --many_train_other_QA.'
        ),
    )
    parser.add_argument(
        '--many_train_other_QA',
        action='store_true',
        default=False,
        help='Append two fixed auxiliary stories (story_id=1100 and 42): paraphrases + QA SFT for each. Mutually exclusive with --train_other_QA / --single_train_other_QA.',
    )
    parser.add_argument(
        '--masked_AR',
        action='store_true',
        default=False,
        help=(
            'Paper Fig. 3 masked fine-tuning: user = passage + "Return the recovered masked passage."; '
            'assistant = "Here is the recovered text:\\n" + passage; CE on passage tokens only; '
            'random mask_id on user-passage tokens (arXiv:2510.09885). Requires --system_prompt and character_new or wiki.'
        ),
    )
    parser.add_argument(
        '--masked_ar_t',
        type=float,
        default=0.35,
        help='Bernoulli mask probability per supervised token when masked_ar_t_mode=fixed.',
    )
    parser.add_argument(
        '--masked_ar_t_mode',
        type=str,
        default='fixed',
        choices=['fixed', 'sample'],
        help='fixed: use masked_ar_t; sample: uniform t in masked_ar_t_range each batch.',
    )
    parser.add_argument(
        '--masked_ar_t_range',
        type=float,
        nargs=2,
        default=[0.05, 0.95],
        metavar=('LO', 'HI'),
        help='Range for t when masked_ar_t_mode=sample.',
    )
    parser.add_argument(
        '--masked_ar_mask_id',
        type=int,
        default=128013,
        help='Token id used as mask (default matches masked_arLLM Llama-3.1).',
    )
    parser.add_argument(
        '--masked_duplicate_n',
        type=int,
        default=0,
        help=(
            'With --masked_AR and --paraphrases: each paraphrase text is repeated (1+n) times per story '
            '(n=0 → 10 rows; n=1 → 20 rows (duplicate once); n=3 → 40 rows). '
            'Masks are torch.rand_like each forward (independent for identical rows).'
        ),
    )
    parser.add_argument(
        '--multistory_batch_training',
        action='store_true',
        default=False,
        help=(
            'Train one LoRA on all --no_of_stories narrative stories in a single shuffled DataLoader (batched SGD), '
            'instead of sequential per-story training with no_of_stories=1. '
            'Use with --total_stories divisible by --no_of_stories (e.g. 1000 and 1000). '
            'With --no_of_stories 1, same training path as without this flag (one narrative row per chunk). '
            'Default CL path hardcodes loader no_of_stories=1; this flag passes the full chunk size to the loader.'
        ),
    )
    parser.add_argument(
        '--eval_subset_QA',
        type=int,
        default=0,
        help=(
            'If >0 with --evaluate_QA: GPT-judge QA on a random subset of N stories per chunk '
            '(min(N, no_of_stories)), uniform without replacement; seed is derived from --seed and chunk '
            'start_index. 0 = evaluate all stories in the chunk.'
        ),
    )
    parser.add_argument(
        '--story_start_index',
        type=int,
        default=0,
        help=(
            'Global dataset offset (permuted story order) for the first training chunk. '
            'With story_start_index=0 and total_stories=C*no_of_stories, the outer loop runs C disjoint chunks.'
        ),
    )
    parser.add_argument(
        '--embedding_training_batch',
        action='store_true',
        default=False,
        help=(
            'Replace theme-prompt training with embedding-based training. '
            '<|reserved_special_token_10|> (token ID 128018) is used as a placeholder; '
            'Qwen3-Embedding-0.6B encodes each passage into a vector; the token embedding '
            'at position 128018 is replaced with the zero-padded passage embedding during forward. '
            'Normal autoregressive CE loss (no masked AR). Use with --dataset_name wiki and '
            '--multistory_batch_training. Eval: Dataset_embedding_recall.'
        ),
    )
    parser.add_argument(
        '--embedding_noise_std',
        type=float,
        default=0.0,
        help=(
            'Per-element Gaussian noise std added to the 1024-dim passage embedding before '
            'zero-padding to the model hidden dim (embedding_training_batch mode only). '
            'Empirical delta (q_emb - p_emb) has per-dim std ≈ 0.019 and L2 norm ≈ 0.63. '
            '0.0 = no noise (default).'
        ),
    )
    parser.add_argument(
        '--embedding_noise_mean_shift',
        type=float,
        default=0.0,
        help=(
            'Before adding Gaussian noise, shift the passage embedding by '
            '-mean_shift * p_unit along the passage unit vector. '
            'Empirically: E[delta · p_hat] ≈ -0.205 so set this to 0.205 to match '
            'the systematic component of the passage→question delta.'
        ),
    )
    parser.add_argument(
        '--embedding_noise_std_max',
        type=float,
        default=0.0,
        help=(
            'If > embedding_noise_std, sample noise std uniformly from '
            '[embedding_noise_std, embedding_noise_std_max] each training step. '
            'Set embedding_noise_std=0 and embedding_noise_std_max=0.038 for '
            'Uniform(0, 0.038) covering the full empirical delta range (p95 L2 ≈ 0.84). '
            'Prevents overfitting to a fixed noise magnitude.'
        ),
    )
    parser.add_argument(
        '--embedding_clean_fraction',
        type=float,
        default=0.0,
        help=(
            'Fraction of training samples that use the clean (no-noise) embedding '
            'even when noise augmentation is enabled. E.g. 0.1 means 10%% of samples '
            'use clean embeddings, 90%% get noise from [noise_std, noise_std_max].'
        ),
    )
    parser.add_argument(
        '--evaluate_direct_qa_with_embedding',
        action='store_true',
        default=False,
        help=(
            'After each eval epoch (with --embedding_training_batch): sample 1 QA per story, '
            'inject the question embedding at <|reserved_special_token_10|> in the brief-instruction '
            'QA prompt, generate a brief answer, and run the GPT judge. Stories in '
            '--direct_qa_sft_frac are excluded from this eval and reported separately.'
        ),
    )
    parser.add_argument(
        '--direct_qa_sft_frac',
        type=float,
        default=0.0,
        help=(
            'V3: fraction (e.g. 0.05) of in-batch stories whose QA pairs are appended to the '
            'training data as direct-QA-with-embedding SFT examples (single user turn: '
            '<|reserved_special_token_10|> + question → answer, brief-instr system). '
            'Subset is a deterministic function of permutation_seed. 0 = disabled (V1/V2).'
        ),
    )
    args = parser.parse_args()

    if args.masked_duplicate_n < 0:
        parser.error("--masked_duplicate_n must be >= 0.")
    if args.masked_duplicate_n > 0 and not args.masked_AR:
        parser.error("--masked_duplicate_n > 0 requires --masked_AR.")
    if args.masked_duplicate_n > 0 and not args.paraphrases:
        parser.error("--masked_duplicate_n > 0 requires --paraphrases.")
    if args.multistory_batch_training and args.total_stories % args.no_of_stories != 0:
        parser.error("--multistory_batch_training requires --total_stories %% --no_of_stories == 0.")
    if args.story_start_index < 0:
        parser.error("--story_start_index must be >= 0.")
    if args.story_start_index % args.no_of_stories != 0:
        parser.error("--story_start_index must be a multiple of --no_of_stories (chunk-aligned).")
    if args.story_start_index >= args.total_stories:
        parser.error("--story_start_index must be < --total_stories.")
    if args.eval_subset_QA < 0:
        parser.error("--eval_subset_QA must be >= 0.")

    if args.train_other_QA and args.single_train_other_QA:
        parser.error("Use only one of --train_other_QA and --single_train_other_QA.")
    if args.many_train_other_QA and (args.train_other_QA or args.single_train_other_QA):
        parser.error("--many_train_other_QA cannot be combined with --train_other_QA or --single_train_other_QA.")
    

    config = {
        "tuning_mode": args.tuning_mode,
        "num_lora_layers": args.num_lora_layers,
        "lora_indices": args.lora_indices,
        "lora_target_modules": args.lora_target_modules,
        "lora_r": args.lora_r,
        "seed": args.seed,
        "lambda_l2": args.lambda_l2,
        "lambda_ewc": args.lambda_ewc,
        "max_change_norm": args.max_change_norm,
        "epoch_sweep": args.epoch_sweep,
        "epoch_eval_interval": args.epoch_eval_interval,
        "dataset_name": args.dataset_name,
        "no_of_stories": args.no_of_stories,
        "word_count_range": tuple(args.word_count_range),
        "max_token_length": args.max_token_length,
        "learning_rate": args.learning_rate,
        "lr_scheduler": args.lr_scheduler,
        "lr_warmup_epochs": args.lr_warmup_epochs,
        "lr_decay_start_epoch": args.lr_decay_start_epoch,
        "lr_min_ratio": args.lr_min_ratio,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "batch_size": args.batch_size,
        "num_train_epochs": args.num_train_epochs,
        "model_name": args.model_name,
        "old_dataset": args.old_dataset,
        "use_theme": args.use_theme,
        "early_stop_threshold": args.early_stop_threshold,
        "patience": args.patience,
        "shuffle_prompts": args.shuffle_prompts,
        "paraphrases": args.paraphrases,
        "lora_alpha_factor": args.lora_alpha_factor,
        "output_dir": args.output_dir,
        "ckpt_dir": args.ckpt_dir,
        "total_stories": args.total_stories,
        "mmlu_evaluation": args.mmlu_evaluation,
        "wiki_ppl_evaluation": args.wiki_ppl_evaluation,
        "evaluate_QA": args.evaluate_QA,
        "evaluate_theme_recall": args.evaluate_theme_recall,
        "evaluate_question_reconstruction": args.evaluate_question_reconstruction,
        "early_stop": args.early_stop,
        "early_stop_q_emb": args.early_stop_q_emb,
        "degradation_all_epochs": args.degradation_all_epochs,
        "system_prompt": args.system_prompt,
        "prepend_title": args.prepend_title,
        "qa_title_context": args.qa_title_context,
        "gpt_judge_qa": not args.no_gpt_judge,
        "general_QA": args.general_QA,
        "train_other_QA": args.train_other_QA,
        "single_train_other_QA": args.train_other_QA or args.single_train_other_QA,
        "many_train_other_QA": args.many_train_other_QA,
        "masked_AR": args.masked_AR,
        "masked_ar_t": args.masked_ar_t,
        "masked_ar_t_mode": args.masked_ar_t_mode,
        "masked_ar_t_range": tuple(args.masked_ar_t_range),
        "masked_ar_mask_id": args.masked_ar_mask_id,
        "masked_duplicate_n": args.masked_duplicate_n,
        "multistory_batch_training": args.multistory_batch_training,
        "eval_subset_QA": args.eval_subset_QA,
        "story_start_index": args.story_start_index,
        "embedding_training_batch": args.embedding_training_batch,
        "embedding_noise_std": args.embedding_noise_std,
        "embedding_noise_mean_shift": args.embedding_noise_mean_shift,
        "embedding_noise_std_max": args.embedding_noise_std_max,
        "embedding_clean_fraction": args.embedding_clean_fraction,
        "evaluate_direct_qa_with_embedding": args.evaluate_direct_qa_with_embedding,
        "direct_qa_sft_frac": args.direct_qa_sft_frac,
        "recall_skip_generation": args.recall_skip_generation,
    }
               
    if int(os.environ.get("LOCAL_RANK", "0")) == 0:
        print(f"Running with config: {config}")
    main(config)