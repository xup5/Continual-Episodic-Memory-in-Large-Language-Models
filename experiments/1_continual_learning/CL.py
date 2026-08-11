#!/usr/bin/env python3
"""
Continual Learning Experiment (experiments4/CL)

Trains T stories sequentially (each to perfect reconstruction via early stopping),
then evaluates recall on all T stories.
Supports instruct and pretrain prompt modes, full/LoRA tuning.

Metrics: tf_token_acc, ppl, gen_token_acc, levenshtein_ratio, rouge_l, GPT judge.
"""

import argparse
import gc
import json
import math
import os
import random
import sys
import time

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
try:
    from peft import LoraConfig, get_peft_model
except ImportError:
    LoraConfig = None
    get_peft_model = None
import Levenshtein

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


def _lcs_length(a, b):
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return 0
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        cur = [0] * (n + 1)
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = max(cur[j - 1], prev[j])
        prev = cur
    return prev[n]


def rouge_l_recall(generated, reference):
    gen_words = generated.lower().strip().split()
    ref_words = reference.lower().strip().split()
    if not ref_words:
        return 1.0 if not gen_words else 0.0
    lcs = _lcs_length(gen_words, ref_words)
    return lcs / len(ref_words)

from evaluation.reconstruction_eval import evaluate_single, set_api_backend as set_backend

WIKI_SYS = "You are a helpful assistant."
CHAR_SYS = ("You are Elias Zhang! Engage with the user in a manner that is true "
            "to Elias Zhang's personality, preferences, and memories.")

WIKI_PATH = os.path.join(REPO_ROOT, 'data', 'wiki_dataset.json')
CHAR_PATH = os.path.join(REPO_ROOT, 'data', 'character_dataset.json')

MLP_MODULES = ["mlp.down_proj", "mlp.up_proj", "mlp.gate_proj"]
ALL_MLP_INDICES = list(range(32))
FOUR_MLP_INDICES = [4, 12, 20, 28]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def apply_l2_gradient(model, reference_params, lambda_l2):
    """Add L2 regularization gradient directly to param.grad (memory-efficient)."""
    for name, param in model.named_parameters():
        if not param.requires_grad or param.grad is None:
            continue
        if name in reference_params:
            ref = reference_params[name].to(param.device)
            param.grad.add_(2 * lambda_l2 * (param.data - ref))
            del ref


def apply_ewc_gradient(model, fisher, reference_params, lambda_ewc):
    """Add EWC gradient directly to param.grad (memory-efficient)."""
    for name, param in model.named_parameters():
        if not param.requires_grad or param.grad is None:
            continue
        if name in fisher and name in reference_params:
            f = fisher[name].to(param.device)
            ref = reference_params[name].to(param.device)
            param.grad.add_(2 * lambda_ewc * f * (param.data - ref))
            del f, ref


def compute_fisher_information(model, input_ids, labels, attention_mask, prompt_len):
    model.eval()
    fisher = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            fisher[name] = torch.zeros_like(param, device="cpu")

    model.zero_grad()
    out = model(input_ids=input_ids, labels=labels, use_cache=False,
                attention_mask=attention_mask)
    out.loss.backward()

    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            fisher[name] = param.grad.detach().pow(2).cpu()

    model.zero_grad()
    return fisher


def update_fisher_running_average(fisher, current_fisher, story_index):
    if fisher is None or story_index == 0:
        return current_fisher
    updated = {}
    t = story_index
    for name in fisher:
        updated[name] = fisher[name] * (t / (t + 1)) + current_fisher[name] / (t + 1)
    return updated


def load_tulu3_prompts(num_prompts=1000, seed=42):
    cache_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tulu3_prompts_1000.json")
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


def opd_step(model, tokenizer, opd_prompts, teacher_state, optimizer,
             opd_batch_size=4, opd_max_new_tokens=256, opd_kl_coef=1.0):
    """On-policy distillation step. Generates from student, scores with teacher,
    updates via importance-sampling policy gradient."""
    model.train()
    batch_texts = random.sample(opd_prompts, min(opd_batch_size, len(opd_prompts)))
    inputs = tokenizer(batch_texts, return_tensors="pt", padding=True,
                       truncation=True, max_length=512).to("cuda")
    prompt_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        generated = model.generate(
            inputs["input_ids"], attention_mask=inputs["attention_mask"],
            max_new_tokens=opd_max_new_tokens, do_sample=True, temperature=1.0,
            pad_token_id=tokenizer.eos_token_id, use_cache=False)
    gen_attn = (generated != tokenizer.pad_token_id).long()
    token_ids = generated[:, 1:]

    student_state = {n: p.data.clone().cpu() for n, p in model.named_parameters()}
    for n, p in model.named_parameters():
        if n in teacher_state:
            src = teacher_state[n]
            p.data.copy_(src.to(p.device) if src.device != p.device else src)
    with torch.no_grad():
        teacher_out = model(input_ids=generated, attention_mask=gen_attn)
        teacher_lp = F.log_softmax(teacher_out.logits[:, :-1], dim=-1)
        teacher_logprobs = teacher_lp.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)
    for n, p in model.named_parameters():
        p.data.copy_(student_state[n].to(p.device))
    del student_state

    student_out = model(input_ids=generated, attention_mask=gen_attn)
    student_lp = F.log_softmax(student_out.logits[:, :-1], dim=-1)
    new_logprobs = student_lp.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)

    mask = (token_ids != tokenizer.pad_token_id).float()
    mask[:, :prompt_len - 1] = 0.0

    old_logprobs = new_logprobs.detach()
    advantages = -opd_kl_coef * (old_logprobs - teacher_logprobs)
    ratio = torch.exp(new_logprobs - old_logprobs)
    loss = -(ratio * advantages * mask).sum() / mask.sum().clamp(min=1)

    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    with torch.no_grad():
        avg_rkl = ((old_logprobs - teacher_logprobs) * mask).sum() / mask.sum().clamp(min=1)
    return avg_rkl.item()


def load_data(dataset_name, seed, T, chunk_id=0):
    if dataset_name == "wiki":
        with open(WIKI_PATH) as f:
            data = json.load(f)
        np.random.seed(seed)
        perm = np.random.permutation(len(data))
        data = [data[i] for i in perm]
        start = chunk_id * T
        data = data[start:start + T]
        return [d["title"] for d in data], [d["cleaned_text"] for d in data]
    elif dataset_name == "character_new":
        with open(CHAR_PATH) as f:
            data = json.load(f)["stories"]
        np.random.seed(seed)
        perm = np.random.permutation(len(data))
        data = [data[i] for i in perm]
        start = chunk_id * T
        data = data[start:start + T]
        return [d["theme"] for d in data], [d["story"] for d in data]
    raise ValueError(f"Unknown dataset: {dataset_name}")


def get_n_chunks(dataset_name, T):
    if dataset_name == "wiki":
        with open(WIKI_PATH) as f:
            n = len(json.load(f))
    elif dataset_name == "character_new":
        with open(CHAR_PATH) as f:
            n = len(json.load(f)["stories"])
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    return n // T


def instruct_train_text(title, passage, dataset_name):
    sys_prompt = WIKI_SYS if dataset_name == "wiki" else CHAR_SYS
    return (
        f"<|start_header_id|>system<|end_header_id|>{sys_prompt}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>"
        f"Reconstruct the story about {title}:<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>"
        f"{passage}<|eot_id|>"
    )


def instruct_eval_prompt(title, dataset_name):
    sys_prompt = WIKI_SYS if dataset_name == "wiki" else CHAR_SYS
    return (
        f"<|start_header_id|>system<|end_header_id|>{sys_prompt}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>"
        f"Reconstruct the story about {title}:<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>"
    )


def check_tf_perfect(model, input_ids, prompt_len):
    """Check if teacher-forced token accuracy is 100% on target tokens."""
    was_training = model.training
    model.eval()
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits[0]
        if prompt_len < input_ids.shape[1]:
            predicted = logits[prompt_len - 1:-1].argmax(-1)
            actual = input_ids[0, prompt_len:]
            perfect = (predicted == actual).all().item()
        else:
            perfect = True
    if was_training:
        model.train()
    return perfect


def _get_lora_indices(tuning_mode):
    if "all" in tuning_mode:
        return ALL_MLP_INDICES
    return FOUR_MLP_INDICES


def _make_lora_config(tuning_mode, lora_rank):
    indices = _get_lora_indices(tuning_mode)
    target_modules = [f"model.layers.{i}.{m}" for i in indices for m in MLP_MODULES]
    return LoraConfig(r=lora_rank, lora_alpha=32, target_modules=target_modules,
                      lora_dropout=0, bias="none")


def train_one_story(model, tokenizer, title, passage, prompt_mode, dataset_name,
                    tuning_mode, lr, max_epochs, lora_rank=4, lora_cl_mode="merge",
                    lambda_l2=0.0, lambda_ewc=0.0,
                    l2_reference_params=None, fisher=None, ewc_reference_params=None,
                    device="cuda"):
    """Train model on one story until perfect reconstruction or max_epochs.
    Returns (model, final_loss, actual_epochs, train_ids_for_fisher)."""

    if prompt_mode == "instruct":
        text = instruct_train_text(title, passage, dataset_name)
        tok = tokenizer(text, return_tensors="pt").to(device)
        input_ids = tok["input_ids"]
        attention_mask = tok["attention_mask"]
        labels = input_ids.clone()
        ah = "<|start_header_id|>assistant<|end_header_id|>"
        prompt_part = text[:text.find(ah)] + ah
        prompt_len = tokenizer(prompt_part, return_tensors="pt")["input_ids"].shape[1]
        labels[0, :prompt_len] = -100
    else:
        tok = tokenizer(passage, return_tensors="pt").to(device)
        input_ids = tok["input_ids"]
        attention_mask = tok["attention_mask"]
        labels = input_ids.clone()
        prompt_len = 1  # BOS only

    if tuning_mode.startswith("lora"):
        if lora_cl_mode == "continuous" and hasattr(model, 'peft_config'):
            training_model = model
        else:
            lora_cfg = _make_lora_config(tuning_mode, lora_rank)
            training_model = get_peft_model(model, lora_cfg)
        params = [p for p in training_model.parameters() if p.requires_grad]
    else:
        training_model = model
        params = list(training_model.parameters())
        for p in params:
            p.requires_grad = True

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0)

    # For LoRA, pre-load regularization data to GPU (small tensors).
    # For full-rank, keep on CPU — model+Fisher+ref+optimizer exceed 80GB GPU.
    l2_ref_gpu = l2_reference_params
    if lambda_l2 > 0 and l2_reference_params is not None and tuning_mode.startswith("lora"):
        try:
            l2_ref_gpu = {n: r.to(device) for n, r in l2_reference_params.items()}
        except torch.cuda.OutOfMemoryError:
            l2_ref_gpu = l2_reference_params

    fisher_gpu = fisher
    ewc_ref_gpu = ewc_reference_params
    if lambda_ewc > 0 and fisher is not None and ewc_reference_params is not None and tuning_mode.startswith("lora"):
        try:
            fisher_gpu = {n: f.to(device, dtype=torch.bfloat16) for n, f in fisher.items()}
            ewc_ref_gpu = {n: r.to(device) for n, r in ewc_reference_params.items()}
        except torch.cuda.OutOfMemoryError:
            if fisher_gpu is not fisher:
                del fisher_gpu
            fisher_gpu = fisher
            ewc_ref_gpu = ewc_reference_params
            torch.cuda.empty_cache()

    actual_epochs = max_epochs
    training_model.train()
    for epoch in range(max_epochs):
        optimizer.zero_grad()
        out = training_model(input_ids=input_ids, labels=labels, use_cache=False,
                             attention_mask=attention_mask)
        out.loss.backward()

        if l2_ref_gpu is not None:
            apply_l2_gradient(training_model, l2_ref_gpu, lambda_l2)

        if fisher_gpu is not None:
            apply_ewc_gradient(training_model, fisher_gpu, ewc_ref_gpu, lambda_ewc)

        optimizer.step()

        if check_tf_perfect(training_model, input_ids, prompt_len):
            actual_epochs = epoch + 1
            print(f"    Perfect recall at epoch {actual_epochs}")
            break

    final_loss = out.loss.item()
    fisher_data = (input_ids, labels, attention_mask, prompt_len)
    del optimizer, params
    if l2_ref_gpu is not None and l2_ref_gpu is not l2_reference_params:
        del l2_ref_gpu
    if fisher_gpu is not None and fisher_gpu is not fisher:
        del fisher_gpu, ewc_ref_gpu
        torch.cuda.empty_cache()

    if tuning_mode.startswith("lora") and lora_cl_mode == "merge":
        model = training_model.merge_and_unload()
        gc.collect()
        torch.cuda.empty_cache()
        return model, final_loss, actual_epochs, fisher_data

    gc.collect()
    torch.cuda.empty_cache()
    return training_model, final_loss, actual_epochs, fisher_data


def evaluate_intermediate(model, tokenizer, titles, passages, prompt_mode, dataset_name,
                          n_stories, do_generation=False, batch_size=16, device="cuda"):
    """Fast intermediate eval: TF accuracy for all stories, optional batch generation for levenshtein."""
    model.eval()
    ah = "<|start_header_id|>assistant<|end_header_id|>"

    tf_accs = []
    for i in range(n_stories):
        if prompt_mode == "instruct":
            tf_text = instruct_train_text(titles[i], passages[i], dataset_name)
            tf_ids = tokenizer(tf_text, return_tensors="pt")["input_ids"].to(device)
            prompt_part = tf_text[:tf_text.find(ah)] + ah
            p_len = tokenizer(prompt_part, return_tensors="pt")["input_ids"].shape[1]
        else:
            tf_ids = tokenizer(passages[i], return_tensors="pt")["input_ids"].to(device)
            n_pt = int(prompt_mode.split("_")[1])
            p_len = min(1 + n_pt, tf_ids.shape[1])

        with torch.no_grad():
            logits = model(input_ids=tf_ids).logits[0]
            if p_len < tf_ids.shape[1]:
                tf_acc = (logits[p_len - 1:-1].argmax(-1) == tf_ids[0, p_len:]).float().mean().item()
            else:
                tf_acc = 1.0
        tf_accs.append(round(tf_acc, 5))

    levs = None
    if do_generation:
        levs = []
        prompts = []
        targets = []
        for i in range(n_stories):
            if prompt_mode == "instruct":
                prompts.append(instruct_eval_prompt(titles[i], dataset_name))
                targets.append(passages[i])
            else:
                full_ids = tokenizer(passages[i], return_tensors="pt")["input_ids"]
                n_pt = int(prompt_mode.split("_")[1])
                p_len = min(1 + n_pt, full_ids.shape[1])
                prompts.append(tokenizer.decode(full_ids[0, :p_len], skip_special_tokens=False))
                targets.append(tokenizer.decode(full_ids[0, p_len:], skip_special_tokens=True)
                               if p_len < full_ids.shape[1] else "")

        old_pad_side = tokenizer.padding_side
        tokenizer.padding_side = 'left'
        for b_start in range(0, n_stories, batch_size):
            b_end = min(b_start + batch_size, n_stories)
            inputs = tokenizer(prompts[b_start:b_end], return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                out_ids = model.generate(
                    **inputs, max_new_tokens=512, do_sample=False,
                    pad_token_id=tokenizer.eos_token_id, use_cache=False)
            p_len_batch = inputs['input_ids'].shape[1]
            for j in range(b_end - b_start):
                new_ids = out_ids[j, p_len_batch:]
                if prompt_mode == "instruct":
                    full_dec = tokenizer.decode(out_ids[j], skip_special_tokens=False)
                    gen = full_dec.split(ah)[-1].split("<|eot_id|>")[0] if ah in full_dec else tokenizer.decode(new_ids, skip_special_tokens=True)
                else:
                    gen = tokenizer.decode(new_ids, skip_special_tokens=True)
                target = targets[b_start + j]
                lev = Levenshtein.ratio(gen[:len(target)].lower().strip(), target.lower().strip())
                levs.append(round(lev, 4))
        tokenizer.padding_side = old_pad_side

    return tf_accs, levs


def evaluate_stories(model, tokenizer, titles, passages, prompt_mode, dataset_name,
                     gpt_judge=False, api_backend="harvard", n_gen_samples=1,
                     device="cuda"):
    model.eval()

    if gpt_judge:
        set_backend(api_backend)

    n_prompt_tokens = 0
    if prompt_mode.startswith("pretrain"):
        n_prompt_tokens = int(prompt_mode.split("_")[1])

    ah = "<|start_header_id|>assistant<|end_header_id|>"
    results = []

    for i, (title, passage) in enumerate(zip(titles, passages)):
        metrics = {"index": i, "title": title, "passage": passage}

        with torch.no_grad():
            if prompt_mode == "instruct":
                tf_text = instruct_train_text(title, passage, dataset_name)
                tf_ids = tokenizer(tf_text, return_tensors="pt")["input_ids"].to(device)
                prompt_part = tf_text[:tf_text.find(ah)] + ah
                prompt_len = tokenizer(prompt_part, return_tensors="pt")["input_ids"].shape[1]

                gen_text = instruct_eval_prompt(title, dataset_name)
                gen_ids = tokenizer(gen_text, return_tensors="pt")["input_ids"].to(device)
                gen_mask = torch.ones_like(gen_ids)

                target_text = passage
            else:
                full_ids = tokenizer(passage, return_tensors="pt")["input_ids"].to(device)
                prompt_len = min(1 + n_prompt_tokens, full_ids.shape[1])
                tf_ids = full_ids
                gen_ids = full_ids[:, :prompt_len]
                gen_mask = torch.ones_like(gen_ids)
                if prompt_len < full_ids.shape[1]:
                    target_text = tokenizer.decode(full_ids[0, prompt_len:],
                                                   skip_special_tokens=True)
                else:
                    target_text = ""

            # --- Teacher-forced metrics ---
            logits = model(input_ids=tf_ids).logits[0]
            if prompt_len < tf_ids.shape[1]:
                rel_logits = logits[prompt_len - 1:-1]
                actual = tf_ids[0, prompt_len:]
                tf_token_acc = (rel_logits.argmax(-1) == actual).float().mean().item()
                log_probs = torch.nn.functional.log_softmax(rel_logits.float(), dim=-1)
                token_lp = log_probs[torch.arange(len(actual), device=device), actual]
                ppl = math.exp(min(-token_lp.mean().item(), 100))
            else:
                tf_token_acc, ppl = 1.0, 1.0

            metrics["tf_token_acc"] = tf_token_acc
            metrics["ppl"] = ppl

            # --- Generation ---
            gen_samples = []
            for s in range(n_gen_samples):
                do_sample = (s > 0)
                gen_kwargs = dict(input_ids=gen_ids, attention_mask=gen_mask,
                                 max_new_tokens=512,
                                 pad_token_id=tokenizer.eos_token_id,
                                 do_sample=do_sample,
                                 use_cache=False)
                if do_sample:
                    gen_kwargs["temperature"] = 1.0

                out_ids = model.generate(**gen_kwargs)
                new_ids = out_ids[0, gen_ids.shape[1]:]

                if prompt_mode == "instruct":
                    full_decoded = tokenizer.decode(out_ids[0], skip_special_tokens=False)
                    if ah in full_decoded:
                        generated = full_decoded.split(ah)[-1].split("<|eot_id|>")[0]
                    else:
                        generated = tokenizer.decode(new_ids, skip_special_tokens=True)
                else:
                    generated = tokenizer.decode(new_ids, skip_special_tokens=True)

                gen_toks = tokenizer.encode(generated, add_special_tokens=False)
                tgt_toks = tokenizer.encode(target_text, add_special_tokens=False)
                min_len = min(len(gen_toks), len(tgt_toks))
                if min_len > 0:
                    gen_token_acc = sum(g == t for g, t in
                                       zip(gen_toks[:min_len], tgt_toks[:min_len])) / min_len
                else:
                    gen_token_acc = 0.0 if len(tgt_toks) > 0 else 1.0

                gen_trunc = generated[:len(target_text)]
                lev = Levenshtein.ratio(gen_trunc.lower().strip(),
                                        target_text.lower().strip())
                rl = rouge_l_recall(generated, target_text)

                gen_samples.append({
                    "greedy": not do_sample,
                    "gen_token_acc": gen_token_acc,
                    "levenshtein_ratio": lev,
                    "rouge_l": rl,
                    "generated_text": generated,
                })

            greedy = gen_samples[0]
            metrics["gen_token_acc"] = greedy["gen_token_acc"]
            metrics["levenshtein_ratio"] = greedy["levenshtein_ratio"]
            metrics["rouge_l"] = greedy["rouge_l"]
            metrics["generated_text"] = greedy["generated_text"]

            if len(gen_samples) > 1:
                sampled = gen_samples[1:]
                metrics["sampled_gen_token_acc_mean"] = float(
                    np.mean([x["gen_token_acc"] for x in sampled]))
                metrics["sampled_levenshtein_mean"] = float(
                    np.mean([x["levenshtein_ratio"] for x in sampled]))
                metrics["sampled_rouge_l_mean"] = float(
                    np.mean([x["rouge_l"] for x in sampled]))

        if gpt_judge and target_text:
            judge_ds = "wikipedia" if dataset_name == "wiki" else "character"
            try:
                result = evaluate_single(passage, greedy["generated_text"],
                                         title=title, dataset=judge_ds)
                if result:
                    result.pop("original_story", None)
                    result.pop("generated_story", None)
                    if dataset_name == "wiki":
                        metrics["gpt_judge_score"] = result.get("final_score")
                        metrics["gpt_judge_adjusted"] = result.get("adjusted_score")
                    else:
                        metrics["gpt_judge_score"] = result.get("all_semantic_mean")
                        metrics["gpt_judge_adjusted"] = result.get("adjusted_semantic_mean")
                    metrics["gpt_judge_detail"] = result
                else:
                    metrics["gpt_judge_score"] = None
            except Exception as e:
                print(f"  GPT judge error for story {i}: {e}")
                metrics["gpt_judge_score"] = None

        results.append(metrics)

        if (i + 1) % max(1, len(titles) // 10) == 0 or i == len(titles) - 1:
            tf_m = np.mean([r["tf_token_acc"] for r in results])
            gen_m = np.mean([r["gen_token_acc"] for r in results])
            lev_m = np.mean([r["levenshtein_ratio"] for r in results])
            rl_m = np.mean([r["rouge_l"] for r in results])
            print(f"  [{i+1}/{len(titles)}] tf={tf_m:.3f} gen={gen_m:.3f} lev={lev_m:.3f} rouge_l={rl_m:.3f}")

    return results


def _build_summary(story_results, train_losses, train_epochs, train_time, eval_time, gpt_judge):
    tf_accs = [r["tf_token_acc"] for r in story_results]
    gen_accs = [r["gen_token_acc"] for r in story_results]
    levs = [r["levenshtein_ratio"] for r in story_results]
    rouge_ls = [r["rouge_l"] for r in story_results]
    ppls = [r["ppl"] for r in story_results]
    summary = {
        "mean_tf_token_acc": float(np.mean(tf_accs)),
        "std_tf_token_acc": float(np.std(tf_accs)),
        "mean_gen_token_acc": float(np.mean(gen_accs)),
        "std_gen_token_acc": float(np.std(gen_accs)),
        "mean_levenshtein": float(np.mean(levs)),
        "std_levenshtein": float(np.std(levs)),
        "mean_rouge_l": float(np.mean(rouge_ls)),
        "std_rouge_l": float(np.std(rouge_ls)),
        "mean_ppl": float(np.mean(ppls)),
        "mean_train_loss": float(np.mean(train_losses)),
        "mean_train_epochs": float(np.mean(train_epochs)),
        "max_train_epochs": int(max(train_epochs)),
        "train_time_sec": train_time,
        "eval_time_sec": eval_time,
    }
    if gpt_judge:
        scores = [r["gpt_judge_score"] for r in story_results
                  if r.get("gpt_judge_score") is not None]
        adj = [r["gpt_judge_adjusted"] for r in story_results
               if r.get("gpt_judge_adjusted") is not None]
        if scores:
            summary["mean_gpt_judge"] = float(np.mean(scores))
            summary["std_gpt_judge"] = float(np.std(scores))
        if adj:
            summary["mean_gpt_judge_adjusted"] = float(np.mean(adj))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, choices=['wiki', 'character_new'])
    parser.add_argument('--T', type=int, required=True)
    parser.add_argument('--prompt_mode', required=True,
                        choices=['instruct', 'pretrain_5', 'pretrain_20'])
    parser.add_argument('--tuning_mode', required=True,
                        choices=['full', 'lora_all_mlp', 'lora_4_mlp'])
    parser.add_argument('--lora_rank', type=int, default=4, choices=[4, 8])
    parser.add_argument('--lora_cl_mode', default='merge', choices=['merge', 'continuous'])
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--lr', type=float, default=None,
                        help='Override learning rate (default: 2.5e-5 for full, 2e-4 for lora)')
    parser.add_argument('--max_epochs', type=int, default=200,
                        help='Max epochs per story (early stops on perfect recall)')
    parser.add_argument('--model_name', default='meta-llama/Meta-Llama-3.1-8B-Instruct')
    parser.add_argument('--output_dir',
                        default=os.path.join(REPO_ROOT, 'output', 'CL'))
    parser.add_argument('--checkpoint_dir',
                        default=os.path.join(REPO_ROOT, 'output', 'CL', 'checkpoints'))
    parser.add_argument('--no_checkpoint', action='store_true',
                        help='Skip saving model checkpoint')
    parser.add_argument('--gpt_judge', action='store_true')
    parser.add_argument('--api_backend', default='harvard', choices=['harvard', 'aws'])
    parser.add_argument('--n_gen_samples', type=int, default=1,
                        help='1=greedy only, 6=1 greedy + 5 sampled at temp=1.0')
    parser.add_argument('--all_chunks', action='store_true',
                        help='Run all non-overlapping chunks of size T from the dataset')
    parser.add_argument('--eval_every', type=int, default=0,
                        help='Evaluate all stories after every N training steps (0=only at end)')
    parser.add_argument('--eval_gen_every', type=int, default=0,
                        help='Include batch generation in intermediate evals every N stories (0=TF only)')
    parser.add_argument('--eval_batch_size', type=int, default=16,
                        help='Batch size for intermediate eval generation')
    parser.add_argument('--lambda_l2', type=float, default=0.0,
                        help='L2 regularization coefficient (penalizes distance from prev story params)')
    parser.add_argument('--lambda_ewc', type=float, default=0.0,
                        help='EWC regularization coefficient (Fisher-weighted distance from prev params)')
    parser.add_argument('--opd_kl_coef', type=float, default=0.0,
                        help='OPD KL coefficient (0 = disabled)')
    parser.add_argument('--opd_steps', type=int, default=10,
                        help='OPD gradient steps after each story')
    parser.add_argument('--opd_batch_size', type=int, default=4)
    parser.add_argument('--opd_max_new_tokens', type=int, default=256)
    parser.add_argument('--opd_num_prompts', type=int, default=1000)
    args = parser.parse_args()

    if args.tuning_mode == "full":
        lr = args.lr or 2.5e-5
    else:
        lr = args.lr or 2e-4
    max_epochs = args.max_epochs
    lora_rank = args.lora_rank
    lora_cl_mode = args.lora_cl_mode
    os.makedirs(args.output_dir, exist_ok=True)

    if args.tuning_mode == "full":
        tuning_stem = "full"
    else:
        tuning_stem = f"{args.tuning_mode}_r{lora_rank}_{lora_cl_mode}"

    reg_stem = ""
    if args.lambda_l2 > 0:
        reg_stem = f"_l2_{args.lambda_l2:g}"
    if args.lambda_ewc > 0:
        reg_stem = f"_ewc_{args.lambda_ewc:g}"
    if args.opd_kl_coef > 0:
        reg_stem = f"_opd_{args.opd_kl_coef:g}"

    def _run_chunk(model, tokenizer, chunk_id, initial_state=None):
        stem = (f"{args.dataset}_T{args.T}_{args.prompt_mode}_"
                f"{tuning_stem}{reg_stem}_seed{args.seed}_chunk{chunk_id}")
        output_file = os.path.join(args.output_dir, f"{stem}.json")
        if os.path.exists(output_file):
            print(f"Chunk {chunk_id} already exists, skipping")
            return model

        print(f"\n=== Chunk {chunk_id} ===")
        set_seed(args.seed + chunk_id * 1000)
        if hasattr(model, 'peft_config'):
            model = model.merge_and_unload()
        if initial_state is not None:
            model.load_state_dict(initial_state)
        titles, passages = load_data(args.dataset, args.seed, args.T, chunk_id)
        print(f"Loaded {len(titles)} stories")

        l2_ref = None
        fisher = None
        ewc_ref = None

        eval_matrix_file = None
        if args.eval_every > 0:
            eval_matrix_file = os.path.join(args.output_dir, f"{stem}_eval_matrix.jsonl")
            if os.path.exists(eval_matrix_file):
                os.remove(eval_matrix_file)

        t0 = time.time()
        train_losses, train_epochs_list = [], []
        for t in range(len(titles)):
            print(f"  [{t+1}/{len(titles)}] Training: {titles[t][:60]}")
            model, loss, actual_ep, fisher_data = train_one_story(
                model, tokenizer, titles[t], passages[t],
                args.prompt_mode, args.dataset, args.tuning_mode,
                lr, max_epochs, lora_rank, lora_cl_mode,
                lambda_l2=args.lambda_l2, lambda_ewc=args.lambda_ewc,
                l2_reference_params=l2_ref, fisher=fisher,
                ewc_reference_params=ewc_ref,
            )
            train_losses.append(loss)
            train_epochs_list.append(actual_ep)

            if args.lambda_l2 > 0:
                l2_ref = {n: p.detach().clone().cpu()
                          for n, p in model.named_parameters()}

            if args.lambda_ewc > 0:
                input_ids, labels, attn_mask, prompt_len = fisher_data
                current_fisher = compute_fisher_information(
                    model, input_ids, labels, attn_mask, prompt_len)
                fisher = update_fisher_running_average(fisher, current_fisher, t)
                ewc_ref = {n: p.detach().clone().cpu()
                           for n, p in model.named_parameters()}

            if args.opd_kl_coef > 0 and opd_prompts:
                trainable = [p for p in model.parameters() if p.requires_grad]
                opd_opt = torch.optim.SGD(trainable, lr=lr)
                for s in range(args.opd_steps):
                    rkl = opd_step(model, tokenizer, opd_prompts, initial_state,
                                   opd_opt, args.opd_batch_size,
                                   args.opd_max_new_tokens, args.opd_kl_coef)
                    if s == 0 or s == args.opd_steps - 1:
                        print(f"    OPD step {s}: avg_rkl={rkl:.4f}")
                del opd_opt, trainable
                gc.collect()
                torch.cuda.empty_cache()

            if args.eval_every > 0 and (t + 1) % args.eval_every == 0:
                do_gen = args.eval_gen_every > 0 and (t + 1) % args.eval_gen_every == 0
                t0_ie = time.time()
                tf_accs, levs = evaluate_intermediate(
                    model, tokenizer, titles, passages,
                    args.prompt_mode, args.dataset,
                    n_stories=t + 1, do_generation=do_gen,
                    batch_size=args.eval_batch_size)
                ie_time = time.time() - t0_ie
                entry = {"after_story": t, "n_stories": t + 1,
                         "eval_time": round(ie_time, 2),
                         "has_generation": do_gen,
                         "tf_accs": tf_accs}
                if levs is not None:
                    entry["levs"] = levs
                with open(eval_matrix_file, 'a') as ef:
                    ef.write(json.dumps(entry) + '\n')
                mean_tf = np.mean(tf_accs)
                gen_str = f" lev={np.mean(levs):.3f}" if levs else ""
                print(f"    Eval ({t+1} stories, {ie_time:.1f}s): tf={mean_tf:.3f}{gen_str}")

        train_time = time.time() - t0

        print(f"  Evaluating {len(titles)} stories...")
        t0_eval = time.time()
        story_results = evaluate_stories(
            model, tokenizer, titles, passages,
            args.prompt_mode, args.dataset,
            args.gpt_judge, args.api_backend, args.n_gen_samples
        )
        eval_time = time.time() - t0_eval

        summary = _build_summary(story_results, train_losses, train_epochs_list,
                                 train_time, eval_time, args.gpt_judge)
        config = vars(args) | {"lr": lr, "max_epochs": max_epochs,
                               "lora_r": lora_rank, "lora_alpha": 32,
                               "chunk_id": chunk_id, "n_chunks": n_chunks,
                               "lambda_l2": args.lambda_l2,
                               "lambda_ewc": args.lambda_ewc,
                               "opd_kl_coef": args.opd_kl_coef,
                               "opd_steps": args.opd_steps}
        output = {"config": config, "train_losses": train_losses,
                  "train_epochs": train_epochs_list, "stories": story_results,
                  "summary": summary}
        with open(output_file, 'w') as f:
            json.dump(output, f, indent=2)
        print(f"  Saved: {output_file}")
        print(f"  tf={summary['mean_tf_token_acc']:.3f} gen={summary['mean_gen_token_acc']:.3f} "
              f"lev={summary['mean_levenshtein']:.3f}")
        return model

    n_chunks = get_n_chunks(args.dataset, args.T)
    print(f"=== CL Experiment (chunks mode) ===")
    print(f"dataset={args.dataset} T={args.T} prompt={args.prompt_mode} "
          f"tuning={tuning_stem} seed={args.seed} n_chunks={n_chunks}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, device_map="auto", torch_dtype=torch.bfloat16,
        attn_implementation="sdpa"
    )
    initial_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    has_reg = args.lambda_l2 > 0 or args.lambda_ewc > 0 or args.opd_kl_coef > 0
    if args.tuning_mode == "full" and has_reg:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    opd_prompts = []
    if args.opd_kl_coef > 0:
        print(f"Loading {args.opd_num_prompts} Tulu3 prompts for OPD...")
        opd_prompts = load_tulu3_prompts(num_prompts=args.opd_num_prompts, seed=args.seed)
        print(f"Loaded {len(opd_prompts)} prompts")

    for chunk_id in range(n_chunks):
        model = _run_chunk(model, tokenizer, chunk_id, initial_state)

    print(f"\nAll {n_chunks} chunks done.")

    if not args.no_checkpoint:
        ckpt_stem = (f"{args.dataset}_T{args.T}_{args.prompt_mode}_"
                     f"{tuning_stem}{reg_stem}_seed{args.seed}")
        ckpt_path = os.path.join(args.checkpoint_dir, ckpt_stem)
        os.makedirs(ckpt_path, exist_ok=True)
        if hasattr(model, 'peft_config'):
            model = model.merge_and_unload()
        model.save_pretrained(ckpt_path)
        tokenizer.save_pretrained(ckpt_path)
        print(f"Checkpoint saved: {ckpt_path}")


if __name__ == "__main__":
    main()
