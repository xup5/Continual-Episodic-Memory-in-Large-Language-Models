from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import torch.nn.functional as F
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
from evaluation.qa_eval import evaluate_qa_batch, compute_summary_statistics, set_api_backend  # noqa: E402
set_api_backend("aws")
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
    load_dataset2,
    collate_fn,
    EXP20_KNOWLEDGE_INSTRUCT_PROMPTS,
    EXP20_NAME_DRILL_PROMPTS,
    exp20_build_facts_list,
    exp20_extract_name_description,
    exp20_select_unrelated_qa,
)
from utils.eval_util import wiki_ppl, MMLU_Full_evaluation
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


# --- condE (--exp20_ki): exp20_f50q30 "augmentation only" recipe ---
# Augmentation knobs mirrored from train_improved.py exp20_f50q30 config block.
# (Training hyperparameters come unchanged from submit.sh COMMON_ARGS.)
EXP20_MAX_FACTS = 50            # max_facts
EXP20_PROMPTS_PER_FACT = 3     # prompts_per_fact
EXP20_QA_UNRELATED_COUNT = 30  # qa_unrelated_count (== qa_train_count)


def _exp20_ki_system_for(system_style):
    """System-prompt body for KI-fact reconstruction, matching the harness's own
    reconstruction classes (Dataset_random_prompts_wiki_system / _newcharacter)."""
    if system_style == "wiki":
        return "You are a helpful assistant."
    if system_style == "character":
        return ("You are Elias Zhang! Engage with the user in a manner that is "
                "true to Elias Zhang's personality, preferences, and memories.")
    raise ValueError(f"system_style must be 'wiki' or 'character', got {system_style!r}")


class DatasetKIFacts(TorchDataset):
    """Knowledge-Instruct facts: 'tell me a fact about {title}' -> fact sentence.

    Content (KI prompt templates, prompts_per_fact sampling) ported from
    train_improved.DatasetKnowledgeInstruct. Tokenization/masking/system-prompt
    follow the harness's reconstruction classes (labels[:user_len] = -100,
    chat template, wiki/character system prompt) rather than train_improved's.
    """

    def __init__(self, title_list, passage_list, facts_list, tokenizer,
                 device="cuda", prompts_per_fact=EXP20_PROMPTS_PER_FACT,
                 system_style="wiki"):
        self.samples = []
        sys_body = _exp20_ki_system_for(system_style)
        n_templates = len(EXP20_KNOWLEDGE_INSTRUCT_PROMPTS)
        assistant_marker = "<|start_header_id|>assistant<|end_header_id|>"
        for title, passage, facts in zip(title_list, passage_list, facts_list):
            for fact in facts:
                used_indices = set()
                for _ in range(prompts_per_fact):
                    available = [i for i in range(n_templates) if i not in used_indices]
                    if not available:
                        available = list(range(n_templates))
                        used_indices.clear()
                    idx = random.choice(available)
                    used_indices.add(idx)

                    ft_prompt = EXP20_KNOWLEDGE_INSTRUCT_PROMPTS[idx].format(fact[0])
                    response = fact[1]

                    text = (
                        f"<|start_header_id|>system<|end_header_id|>"
                        f"{sys_body}"
                        f"<|eot_id|>"
                        f"<|start_header_id|>user<|end_header_id|>"
                        f"{ft_prompt}"
                        f"<|eot_id|>"
                        f"<|start_header_id|>assistant<|end_header_id|>"
                        f"{response}"
                        f"<|eot_id|>"
                    )

                    tokenized = tokenizer(text, return_tensors="pt").to(device)
                    input_ids = tokenized["input_ids"][0]
                    attention_mask = tokenized["attention_mask"][0]

                    labels = input_ids.clone()
                    assistant_start = text.find(assistant_marker)
                    user_part = tokenizer(
                        text[:assistant_start] + assistant_marker, return_tensors="pt"
                    )
                    user_len = user_part["input_ids"].shape[1]
                    labels[:user_len] = -100

                    self.samples.append({
                        "input_ids": input_ids,
                        "labels": labels,
                        "attention_mask": attention_mask,
                        "title": title,
                        "passage": "exp20_ki_fact",
                    })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.samples[i] for i in idx]
        return self.samples[idx]


def _get_training_dataloader_exp20_ki(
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
    use_theme,
    shuffle_prompts,
    system_prompt,
    dist_rank=None,
    dist_world_size=None,
):
    """condE / --exp20_ki assembly: ConcatDataset of
        [paraphrase/passage reconstruction, KI facts (cap 50), 30 unrelated QA,
         name-drill], all in the harness's own tokenization/masking format.
    """
    if dataset_name == "wiki":
        system_style = "wiki"
    elif "character" in dataset_name:
        system_style = "character"
    else:
        raise RuntimeError("--exp20_ki requires --dataset_name wiki or character*")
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
    title_list = dataset["title_list"]
    passage_list = dataset["passage_list"]
    paraphrased_list = dataset["paraphrased_list"]
    qa_lists = dataset["QA_lists"]

    # (3) Paraphrase + passage reconstruction — harness's existing mechanism.
    if paraphrases:
        stories, titles = _expand_paraphrase_rows_for_masked_dup(
            title_list, paraphrased_list, 0
        )
        recon_ds = TrainingDatasetClass(
            titles, stories, tokenizer, device=device, use_theme=use_theme,
            shuffle_prompts=shuffle_prompts, finetuning_prompt=None,
        )
    else:
        recon_ds = TrainingDatasetClass(
            title_list, passage_list, tokenizer, device=device, use_theme=use_theme,
            shuffle_prompts=shuffle_prompts, finetuning_prompt=None,
        )

    # (1) KI facts — generated on the fly (no `facts` field in harness JSON),
    #     from passage + paraphrase variants, capped to max_facts=50.
    facts_list = [
        exp20_build_facts_list(
            t, p, paraphrased_list[i] if i < len(paraphrased_list) else [],
            use_paraphrases=True, max_facts=EXP20_MAX_FACTS,
        )
        for i, (t, p) in enumerate(zip(title_list, passage_list))
    ]
    ki_ds = DatasetKIFacts(
        title_list, passage_list, facts_list, tokenizer, device=device,
        prompts_per_fact=EXP20_PROMPTS_PER_FACT, system_style=system_style,
    )

    # (2) 30 UNRELATED QA from OTHER stories (own QA held out for eval).
    qa_lists_for_training, qa_info = exp20_select_unrelated_qa(
        dataset_name, title_list, qa_lists, EXP20_QA_UNRELATED_COUNT, permutation_seed,
    )
    unrelated_pairs = [pair for per_story in qa_lists_for_training for pair in per_story]
    qa_ds = QAPairsSFTDataset(
        tokenizer, device, use_elias, unrelated_pairs,
        title="exp20_unrelated_qa", passage_tag="exp20_unrelated_qa",
    )

    # (4) Name-anchoring drill — description -> title (harness QA format).
    name_drill_pairs = []
    for title, passage in zip(title_list, passage_list):
        desc = exp20_extract_name_description(title, passage)
        if not desc:
            continue
        for tmpl in EXP20_NAME_DRILL_PROMPTS:
            name_drill_pairs.append((tmpl.format(desc), title))
    name_ds = QAPairsSFTDataset(
        tokenizer, device, use_elias, name_drill_pairs,
        title="exp20_name_drill", passage_tag="exp20_name_drill",
    )

    parts = [d for d in (recon_ds, ki_ds, qa_ds, name_ds) if d is not None and len(d) > 0]
    print(
        "exp20_ki (condE): assembled ConcatDataset — "
        f"reconstruction={len(recon_ds)}, KI_facts={len(ki_ds)}, "
        f"unrelated_QA={len(qa_ds)}, name_drill={len(name_ds)} | QA: {qa_info}"
    )
    combined = ConcatDataset(parts)
    return _build_train_dataloader(combined, batch_size, collate_fn, dist_rank, dist_world_size)


FIXED_AUX_STORY_ID = 1100
# Second fixed auxiliary story for --many_train_other_QA (paraphrases + 10 QA; distinct from FIXED_AUX_STORY_ID).
FIXED_AUX_STORY_ID_2 = 42
# Additional held-out stories (IDs 1001-1100 in backup dataset) for --five_train_other_QA.
FIXED_AUX_STORY_ID_3 = 1099
FIXED_AUX_STORY_ID_4 = 1098
FIXED_AUX_STORY_ID_5 = 1097
FIXED_AUX_STORY_ID_6 = 1096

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
    five_train_other_qa=False,
    masked_ar=False,
    masked_duplicate_n=0,
    exp20_ki=False,
    dist_rank=None,
    dist_world_size=None,
):
    """get_training_dataloader, optionally concatenating general QA SFT and/or fixed auxiliary stories (paraphrases + QA).

    Returns (data_loader, train_sampler) where train_sampler is a DistributedSampler or None.
    """
    if exp20_ki:
        if old_dataset:
            raise RuntimeError("--exp20_ki is not supported with --old_dataset")
        return _get_training_dataloader_exp20_ki(
            dataset_name=dataset_name,
            tokenizer=tokenizer,
            TrainingDatasetClass=TrainingDatasetClass,
            paraphrases=paraphrases,
            no_of_stories=no_of_stories,
            start_index=start_index,
            word_count_range=word_count_range,
            max_token_length=max_token_length,
            permutation_seed=permutation_seed,
            batch_size=batch_size,
            device=device,
            use_theme=use_theme,
            shuffle_prompts=shuffle_prompts,
            system_prompt=system_prompt,
            dist_rank=dist_rank,
            dist_world_size=dist_world_size,
        )
    if not general_qa and not single_train_other_qa and not many_train_other_qa and not five_train_other_qa:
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
        if dist_world_size is not None and int(dist_world_size) > 1:
            ds = base_loader.dataset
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
        return base_loader, None
    if old_dataset:
        raise RuntimeError(
            "--general_QA / --train_other_QA / --single_train_other_QA / --many_train_other_QA are not supported with --old_dataset"
        )
    if masked_ar and old_dataset:
        raise RuntimeError("--masked_AR paper format does not support --old_dataset")
    if (single_train_other_qa or many_train_other_qa or five_train_other_qa) and not (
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

    if five_train_other_qa:
        for _sid, _stag in [
            (FIXED_AUX_STORY_ID, "id1100"),
            (FIXED_AUX_STORY_ID_3, f"id{FIXED_AUX_STORY_ID_3}"),
            (FIXED_AUX_STORY_ID_4, f"id{FIXED_AUX_STORY_ID_4}"),
            (FIXED_AUX_STORY_ID_5, f"id{FIXED_AUX_STORY_ID_5}"),
            (FIXED_AUX_STORY_ID_6, f"id{FIXED_AUX_STORY_ID_6}"),
        ]:
            _append_one_fixed_story(_sid, _stag)
    elif many_train_other_qa:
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
    opd_kl_coef = config.get("opd_kl_coef", 0.0)
    opd_steps = config.get("opd_steps", 10)
    opd_batch_size = config.get("opd_batch_size", 4)
    opd_max_new_tokens = config.get("opd_max_new_tokens", 256)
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
    total_stories = config["total_stories"]
    mmlu_evaluation = config["mmlu_evaluation"]
    wiki_ppl_evaluation = config["wiki_ppl_evaluation"]
    evaluate_QA = config["evaluate_QA"]
    evaluate_theme_recall = config["evaluate_theme_recall"]
    evaluate_question_reconstruction = config.get("evaluate_question_reconstruction", False)
    early_stop = config["early_stop"]
    system_prompt = config["system_prompt"]
    prepend_title = config["prepend_title"]
    gpt_judge_qa = config.get("gpt_judge_qa", True)
    general_qa = config.get("general_QA", False)
    single_train_other_qa = config.get("single_train_other_QA", False) or config.get("train_other_QA", False)
    many_train_other_qa = config.get("many_train_other_QA", False)
    five_train_other_qa = config.get("five_train_other_QA", False)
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
    if five_train_other_qa and (single_train_other_qa or many_train_other_qa):
        raise RuntimeError("--five_train_other_QA cannot be combined with --single_train_other_QA or --many_train_other_QA.")

    exp20_ki = config.get("exp20_ki", False)
    if exp20_ki:
        if general_qa or single_train_other_qa or many_train_other_qa or five_train_other_qa or masked_ar:
            raise RuntimeError(
                "--exp20_ki (condE) cannot be combined with --general_QA / --*_train_other_QA / --masked_AR."
            )
        if not system_prompt:
            raise RuntimeError("--exp20_ki requires --system_prompt (wiki/character system-prompt variants).")
        if not (dataset_name == "wiki" or "character" in dataset_name):
            raise RuntimeError("--exp20_ki requires --dataset_name wiki or character*.")
        if not paraphrases:
            # exp20_f50q30 uses use_paraphrases=True: the reconstruction component
            # trains all 10 paraphrase variants. Force it on so condE is faithful.
            paraphrases = True

    save_checkpoint_dir = config.get("save_checkpoint_dir", None)

    multistory_batch_training = bool(config.get("multistory_batch_training", False))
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
    if five_train_other_qa and is_main:
        _five_ids = [FIXED_AUX_STORY_ID, FIXED_AUX_STORY_ID_3, FIXED_AUX_STORY_ID_4, FIXED_AUX_STORY_ID_5, FIXED_AUX_STORY_ID_6]
        print(f"five_train_other_QA: appending paraphrases + QA SFT from 5 fixed story IDs: {_five_ids} to the training set.")
    if exp20_ki and is_main:
        print(
            "exp20_ki (condE): AUGMENTATION-ONLY exp20_f50q30 recipe — training set = "
            "KI-facts (max_facts=50, prompts_per_fact=3) + 30 UNRELATED QA (own QA held out) "
            "+ paraphrase/passage reconstruction (10 variants) + name-drill. "
            "Hyperparameters unchanged from COMMON_ARGS."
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
    opd_prompts = None
    if opd_kl_coef > 0:
        opd_prompts = load_tulu3_prompts()
        if is_main:
            print(f"OPD enabled: kl_coef={opd_kl_coef}, steps={opd_steps}, "
                  f"batch={opd_batch_size}, loaded {len(opd_prompts)} prompts", flush=True)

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
            attn_implementation="flash_attention_2",
        )
        original_params = {name: param.clone().detach() for name, param in model.named_parameters()}
        ref_state_dict_cpu = None

    torch.cuda.empty_cache()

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
    if world_size > 1 and early_stop:
        raise RuntimeError("early_stop is not supported with multi-GPU FSDP; omit --early_stop.")

    if world_size > 1:
        start_list = [start_index]
        dist.broadcast_object_list(start_list, src=0)
        start_index = start_list[0]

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
                five_train_other_qa=five_train_other_qa,
                system_prompt=system_prompt,
                masked_ar=masked_ar,
                masked_duplicate_n=masked_duplicate_n,
                exp20_ki=exp20_ki,
                dist_rank=rank if use_fsdp_lora else None,
                dist_world_size=world_size if use_fsdp_lora else None,
            )
            
            if tuning_mode == "lora":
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

            for epoch in range(num_train_epochs):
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

                if opd_kl_coef > 0 and opd_prompts:
                    trainable = [p for p in training_model.parameters() if p.requires_grad]
                    opd_opt = torch.optim.SGD(trainable, lr=learning_rate)
                    for s in range(opd_steps):
                        opd_loss, rkl = opd_step_lora(
                            training_model, tokenizer, opd_prompts,
                            opd_batch_size=opd_batch_size,
                            opd_max_new_tokens=opd_max_new_tokens,
                            opd_kl_coef=opd_kl_coef,
                            use_fsdp=use_fsdp)
                        opd_loss.backward()
                        opd_opt.step()
                        opd_opt.zero_grad()
                        if is_main and (s == 0 or s == opd_steps - 1):
                            print(f"    OPD step {s}: avg_rkl={rkl:.4f}", flush=True)
                    del opd_opt, trainable
                    gc.collect()
                    torch.cuda.empty_cache()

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
                        dataset_name=dataset_name,
                    )
                    if is_main:
                        results = ev
                    if world_size > 1:
                        dist.barrier()
                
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
                        # Clone merged weights to CPU while params are still materialized as 2-D.
                        # After the summon context exits, FSDP restores 1-D sharded storage,
                        # corrupting the model's nn.Parameter objects in-place.
                        _merged_sd = {n.replace("._fsdp_wrapped_module", ""): p.data.cpu().clone() for n, p in model.named_parameters()}
                        for n, b in model.named_buffers():
                            _merged_sd[n.replace("._fsdp_wrapped_module", "")] = b.cpu().clone()
                        if save_checkpoint_dir and is_main:
                            _fsdp_clean_sd = _merged_sd
                    # summon context exited; model params are corrupted 1-D FSDP shards.
                    # Reload a fresh base model and inject the merged weights.
                    del model, training_model
                    torch.cuda.empty_cache()
                    model = AutoModelForCausalLM.from_pretrained(
                        model_name,
                        torch_dtype=torch.bfloat16,
                        attn_implementation="sdpa",
                        low_cpu_mem_usage=True,
                    )
                    # Filter _merged_sd to only keys the fresh model expects
                    # (rotary_emb.inv_freq is a buffer in FSDP but computed on-the-fly by from_pretrained)
                    _expected = set(model.state_dict().keys())
                    _merged_sd = {k: v for k, v in _merged_sd.items() if k in _expected}
                    model.load_state_dict(_merged_sd, strict=True)
                    model = model.to(device=train_device)
                    if not (save_checkpoint_dir and is_main):
                        del _merged_sd
                    torch.cuda.empty_cache()
                else:
                    model = training_model.merge_and_unload()
                    _fsdp_clean_sd = None

            if save_checkpoint_dir and is_main:
                ckpt_name = f"merged_{dataset_name}_N{no_of_stories}_s{start_index + story_idx * no_of_stories}_r{lora_r}_ep{num_train_epochs}"
                ckpt_path = os.path.join(save_checkpoint_dir, ckpt_name)
                os.makedirs(ckpt_path, exist_ok=True)
                print(f"Saving merged checkpoint to {ckpt_path}", flush=True)
                if _fsdp_clean_sd is not None:
                    clean_sd = _fsdp_clean_sd
                else:
                    clean_sd = {n: p.data.cpu() for n, p in model.named_parameters()}
                    for n, b in model.named_buffers():
                        clean_sd[n] = b.cpu()
                model.save_pretrained(ckpt_path, state_dict=clean_sd, safe_serialization=True)
                tokenizer.save_pretrained(ckpt_path)
                del clean_sd, _fsdp_clean_sd
                print(f"Checkpoint saved.", flush=True)
            if save_checkpoint_dir and world_size > 1:
                dist.barrier()

            if tuning_mode == "full" and lambda_l2 > 0:
                previous_story_params = {name: param.clone().detach() for name, param in model.named_parameters()}
            
            if lambda_ewc > 0:
                ewc_reference_params = {name: param.clone().detach() for name, param in model.named_parameters()}
        
        if not epoch_sweep:
            # After LoRA merge, model is a plain (non-FSDP) module with fully materialized weights.
            # Pass use_fsdp=False so _fsdp_summon_for_generate uses nullcontext() instead of
            # trying summon_full_params on a non-FSDP model.
            eval_use_fsdp = use_fsdp and tuning_mode == "full"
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
                use_fsdp=eval_use_fsdp,
                is_main=is_main,
                dataset_name=dataset_name,
            )
            if is_main:
                results = ev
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


def _decode_generated_only(tokenizer, outputs: torch.Tensor, input_ids: torch.Tensor) -> list:
    """Decode only tokens produced after the prompt (avoids brittle string splits on chat markers)."""
    inp_len = min(input_ids.shape[1], outputs.shape[1])
    gen_ids = outputs[:, inp_len:]
    return tokenizer.batch_decode(gen_ids, skip_special_tokens=True)


def load_tulu3_prompts(num_prompts=1000, seed=42):
    cache_path = os.path.join(REPO_ROOT, 'data', 'tulu3_prompts_1000.json')
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            prompts = json.load(f)[:num_prompts]
    else:
        from datasets import load_dataset as hf_load_dataset
        ds = hf_load_dataset("allenai/tulu-3-sft-mixture", split="train", streaming=True)
        prompts = []
        for example in ds:
            if len(prompts) >= num_prompts:
                break
            messages = example.get("messages", [])
            user_msg = next((m["content"] for m in messages if m["role"] == "user"), None)
            if user_msg is None:
                continue
            text = (
                "<|start_header_id|>system<|end_header_id|>"
                "You are a helpful assistant."
                "<|eot_id|>"
                "<|start_header_id|>user<|end_header_id|>"
                f"{user_msg}"
                "<|eot_id|>"
                "<|start_header_id|>assistant<|end_header_id|>"
            )
            prompts.append(text)
    random.Random(seed).shuffle(prompts)
    return prompts


def opd_step_lora(training_model, tokenizer, opd_prompts,
                  opd_batch_size=4, opd_max_new_tokens=256, opd_kl_coef=1.0,
                  use_fsdp=False):
    """On-policy distillation for FSDP-wrapped LoRA model.
    Teacher = base model (LoRA disabled). Student = base + LoRA."""
    training_model.train()
    device = next(training_model.parameters()).device

    batch_texts = random.sample(opd_prompts, min(opd_batch_size, len(opd_prompts)))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    inputs = tokenizer(batch_texts, return_tensors="pt", padding=True,
                       truncation=True, max_length=512).to(device)
    prompt_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        with _fsdp_summon_for_generate(training_model, use_fsdp):
            generated = training_model.generate(
                inputs["input_ids"], attention_mask=inputs["attention_mask"],
                max_new_tokens=opd_max_new_tokens, do_sample=True, temperature=1.0,
                pad_token_id=tokenizer.eos_token_id)
    gen_attn = (generated != tokenizer.pad_token_id).long()
    token_ids = generated[:, 1:]

    peft_model = training_model.module if use_fsdp else training_model
    peft_model.disable_adapter_layers()
    with torch.no_grad():
        teacher_out = training_model(input_ids=generated, attention_mask=gen_attn)
        teacher_lp = F.log_softmax(teacher_out.logits[:, :-1], dim=-1)
        teacher_logprobs = teacher_lp.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)
    peft_model.enable_adapter_layers()

    student_out = training_model(input_ids=generated, attention_mask=gen_attn)
    student_lp = F.log_softmax(student_out.logits[:, :-1], dim=-1)
    new_logprobs = student_lp.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)

    mask = (token_ids != tokenizer.pad_token_id).float()
    mask[:, :prompt_len - 1] = 0.0

    old_logprobs = new_logprobs.detach()
    advantages = -opd_kl_coef * (old_logprobs - teacher_logprobs)
    ratio = torch.exp(new_logprobs - old_logprobs)
    loss = -(ratio * advantages * mask).sum() / mask.sum().clamp(min=1)

    with torch.no_grad():
        avg_rkl = ((old_logprobs - teacher_logprobs) * mask).sum() / mask.sum().clamp(min=1)
    return loss, avg_rkl.item()


def _fsdp_summon_for_generate(model, use_fsdp):
    """FSDP + HF/PEFT generate(): inner `generate` calls the base submodule and bypasses FSDP forward,
    so embedding weights stay sharded (RuntimeError: 'weight' must be 2-D). Materialize full params only
    for generate; writeback=False restores sharded state after the context (training is unaffected).
    Normal model(...) eval forwards do not use this — they go through FSDP."""
    if not use_fsdp:
        return nullcontext()
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    return FSDP.summon_full_params(model, writeback=False, recurse=True)


def run_evaluation(model, tokenizer, theme_recall_data_loader, QA_data_loader, data_loader, 
                   epoch, start_index, t, mmlu_evaluation, wiki_ppl_evaluation, evaluate_QA,
                   evaluate_theme_recall, no_of_stories, results, output_filename, 
                   actual_epochs=None, story_actual_epochs=None, gpt_judge_qa=True,
                   use_fsdp=False, is_main=True, train_mean_loss=None,
                   question_recall_data_loader=None, evaluate_question_reconstruction=False,
                   dataset_name="character_new"):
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

    if evaluate_theme_recall and theme_recall_results and is_main:
        _recon_ds = "wikipedia" if dataset_name == "wiki" else "character"
        print(f"Final | Theme recall GPT reconstruction judge ({len(theme_recall_results)} stories, dataset={_recon_ds})", flush=True)
        _recon_evals = recon_evaluate_batch(
            theme_recall_results, dataset=_recon_ds,
            passage_key="passage", generated_key="generated_answer", title_key="title",
            max_workers=int(os.environ.get("QA_EVAL_MAX_WORKERS", "5")),
            show_progress=bool(sys.stdout.isatty()),
        )
        for _ri, _rev in enumerate(_recon_evals):
            if _rev is not None:
                theme_recall_results[_ri]["gpt_reconstruction"] = _rev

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
    parser.add_argument('--opd_kl_coef', type=float, default=0.0,
                        help='On-policy distillation KL coefficient (0 = disabled). Teacher = base model (LoRA disabled).')
    parser.add_argument('--opd_steps', type=int, default=10,
                        help='OPD gradient steps after each training epoch')
    parser.add_argument('--opd_batch_size', type=int, default=4,
                        help='Batch size for OPD generation')
    parser.add_argument('--opd_max_new_tokens', type=int, default=256,
                        help='Max new tokens for OPD generation')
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
    parser.add_argument('--total_stories', type=int, default=1000, help='Total number of stories in dataset')
    parser.add_argument('--mmlu_evaluation', action='store_true', default=False, help='Use MMLU evaluation')
    parser.add_argument('--wiki_ppl_evaluation', action='store_true', default=False, help='Use Wiki PPL evaluation')
    parser.add_argument('--evaluate_QA', action='store_true', default=False, help='Evaluate QA')
    parser.add_argument('--early_stop', action='store_true', default=False, help='Enable early stopping when perfect recall is achieved')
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
        '--five_train_other_QA',
        action='store_true',
        default=False,
        help='Append five held-out auxiliary stories (story_ids 1096-1100 from backup dataset): paraphrases + QA SFT for each (50 QA pairs). Mutually exclusive with --single_train_other_QA / --many_train_other_QA.',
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
        '--exp20_ki',
        action='store_true',
        default=False,
        help=(
            'condE: exp20_f50q30 "augmentation only" recipe. Training set = KI-facts '
            '(facts generated on the fly, max_facts=50, prompts_per_fact=3) + 30 UNRELATED '
            'QA from other stories (story\'s own QA held out for eval) + paraphrase/passage '
            'reconstruction (forces --paraphrases) + name-anchoring drill, all in the harness '
            'tokenization/masking format. Requires --system_prompt and wiki/character*. '
            'Mutually exclusive with --general_QA / --*_train_other_QA / --masked_AR.'
        ),
    )
    parser.add_argument(
        '--save_checkpoint_dir',
        type=str,
        default=None,
        help='Save merged model checkpoint to this directory after training.',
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
    if args.five_train_other_QA and (args.train_other_QA or args.single_train_other_QA or args.many_train_other_QA):
        parser.error("--five_train_other_QA cannot be combined with --train_other_QA, --single_train_other_QA, or --many_train_other_QA.")
    if args.exp20_ki:
        if args.general_QA or args.train_other_QA or args.single_train_other_QA or args.many_train_other_QA or args.five_train_other_QA or args.masked_AR:
            parser.error("--exp20_ki cannot be combined with --general_QA / --*_train_other_QA / --masked_AR.")
        if not args.system_prompt:
            parser.error("--exp20_ki requires --system_prompt.")
        if not (args.dataset_name == "wiki" or "character" in args.dataset_name):
            parser.error("--exp20_ki requires --dataset_name wiki or character*.")

    config = {
        "tuning_mode": args.tuning_mode,
        "num_lora_layers": args.num_lora_layers,
        "lora_indices": args.lora_indices,
        "lora_target_modules": args.lora_target_modules,
        "lora_r": args.lora_r,
        "seed": args.seed,
        "lambda_l2": args.lambda_l2,
        "lambda_ewc": args.lambda_ewc,
        "opd_kl_coef": args.opd_kl_coef,
        "opd_steps": args.opd_steps,
        "opd_batch_size": args.opd_batch_size,
        "opd_max_new_tokens": args.opd_max_new_tokens,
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
        "total_stories": args.total_stories,
        "mmlu_evaluation": args.mmlu_evaluation,
        "wiki_ppl_evaluation": args.wiki_ppl_evaluation,
        "evaluate_QA": args.evaluate_QA,
        "evaluate_theme_recall": args.evaluate_theme_recall,
        "evaluate_question_reconstruction": args.evaluate_question_reconstruction,
        "early_stop": args.early_stop,
        "system_prompt": args.system_prompt,
        "prepend_title": args.prepend_title,
        "qa_title_context": args.qa_title_context,
        "gpt_judge_qa": not args.no_gpt_judge,
        "general_QA": args.general_QA,
        "train_other_QA": args.train_other_QA,
        "single_train_other_QA": args.train_other_QA or args.single_train_other_QA,
        "many_train_other_QA": args.many_train_other_QA,
        "five_train_other_QA": args.five_train_other_QA,
        "masked_AR": args.masked_AR,
        "masked_ar_t": args.masked_ar_t,
        "masked_ar_t_mode": args.masked_ar_t_mode,
        "masked_ar_t_range": tuple(args.masked_ar_t_range),
        "masked_ar_mask_id": args.masked_ar_mask_id,
        "masked_duplicate_n": args.masked_duplicate_n,
        "exp20_ki": args.exp20_ki,
        "multistory_batch_training": args.multistory_batch_training,
        "save_checkpoint_dir": args.save_checkpoint_dir,
        "eval_subset_QA": args.eval_subset_QA,
        "story_start_index": args.story_start_index,
    }
               
    if int(os.environ.get("LOCAL_RANK", "0")) == 0:
        print(f"Running with config: {config}")
    main(config)