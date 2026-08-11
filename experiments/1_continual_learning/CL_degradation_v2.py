#!/usr/bin/env python3
"""
CL training with integrated base capability degradation evaluation (v2).

Trains T stories sequentially, evaluating the v1 benchmark suite at specified
story counts. Supports full-rank and all LoRA configs.

Benchmark suite v1: arc_challenge, winogrande, hellaswag(500), mmlu(500),
                    wikitext_ppl.
"""

import argparse
import json
import os
import sys
import time

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, REPO_ROOT)

os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'

import torch

_CL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _CL_DIR)

from CL import (
    set_seed, load_data, train_one_story,
)

import lm_eval
from lm_eval.models.huggingface import HFLM


BENCHMARKS = [
    # (task_name, limit, batch_size)
    ('arc_challenge', None, 16),
    ('winogrande', None, 16),
    ('hellaswag', 500, 16),
    ('mmlu', 500, 16),
    # IFEval removed: 3.9h/eval point = 96% of total eval time (May 11)
    ('wikitext', None, 1),
]

PRIMARY_METRICS = {
    'arc_challenge': 'acc_norm,none',
    'winogrande': 'acc,none',
    'hellaswag': 'acc_norm,none',
    'mmlu': 'acc,none',
    'wikitext': 'word_perplexity,none',
}


def run_benchmarks(model, tokenizer):
    """Run v1 benchmark suite. Returns dict of per-task scores."""
    scores = {}
    for task_name, limit, batch_size in BENCHMARKS:
        t0 = time.time()
        try:
            lm = HFLM(pretrained=model, tokenizer=tokenizer,
                       batch_size=batch_size, max_length=8000)
            result = lm_eval.simple_evaluate(
                model=lm,
                tasks=[task_name],
                limit=limit,
                batch_size=batch_size,
                num_fewshot=0,
                apply_chat_template=False,
            )
            task_results = result['results'].get(task_name, {})
            primary_key = PRIMARY_METRICS.get(task_name)
            primary = task_results.get(primary_key)
            if primary is None and task_results:
                primary = next((v for v in task_results.values()
                                if isinstance(v, (int, float))), None)
            scores[task_name] = {
                'primary_metric': primary,
                'primary_key': primary_key,
                'all_metrics': {k: v for k, v in task_results.items()
                                if not k.startswith('alias')},
                'eval_seconds': round(time.time() - t0, 1),
                'limit': limit,
            }
            val = f'{primary:.4f}' if primary is not None else 'NONE'
            print(f'  {task_name}: {val} ({time.time()-t0:.0f}s)', flush=True)
        except Exception as e:
            print(f'  WARNING: {task_name} failed: {e}', flush=True)
            scores[task_name] = {
                'primary_metric': None,
                'primary_key': PRIMARY_METRICS.get(task_name),
                'all_metrics': {},
                'eval_seconds': round(time.time() - t0, 1),
                'limit': limit,
                'error': str(e),
            }
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, choices=['wiki', 'character_new'])
    parser.add_argument('--T', type=int, default=1000)
    parser.add_argument('--eval_at', type=str, default='1,2,5,10,20,50,100,200,500,1000',
                        help='Comma-separated story counts at which to evaluate')
    parser.add_argument('--tuning_mode', default='full',
                        choices=['full', 'lora_all_mlp', 'lora_4_mlp'])
    parser.add_argument('--lora_rank', type=int, default=4)
    parser.add_argument('--lora_cl_mode', default='merge', choices=['merge', 'continuous'])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--max_epochs', type=int, default=200)
    parser.add_argument('--model_name', default='meta-llama/Llama-3.1-8B-Instruct')
    parser.add_argument('--output_dir',
                        default=os.path.join(REPO_ROOT, 'output', 'CL'))
    args = parser.parse_args()

    lr = args.lr or (2.5e-5 if args.tuning_mode == 'full' else 2e-4)
    eval_points = sorted(set(int(x) for x in args.eval_at.split(',')))
    eval_set = set(eval_points)
    os.makedirs(args.output_dir, exist_ok=True)

    if args.tuning_mode == 'full':
        tuning_stem = 'full'
    else:
        tuning_stem = f'{args.tuning_mode}_r{args.lora_rank}_{args.lora_cl_mode}'

    stem = f'{args.dataset}_T{args.T}_instruct_{tuning_stem}_seed{args.seed}_degradation_v2'
    output_file = os.path.join(args.output_dir, f'{stem}.json')

    # Resume support
    resume_from = 0
    checkpoints = []
    train_losses = []
    train_epochs = []

    if os.path.exists(output_file):
        with open(output_file) as f:
            partial = json.load(f)
        checkpoints = partial.get('checkpoints', [])
        train_losses = partial.get('train_losses', [])
        train_epochs = partial.get('train_epochs', [])
        resume_from = len(train_losses)
        if resume_from >= args.T:
            print(f'Already complete ({resume_from}/{args.T} stories). Delete to re-run.')
            return
        print(f'Resuming from story {resume_from} (have {len(checkpoints)} checkpoints)', flush=True)

    from transformers import AutoTokenizer, AutoModelForCausalLM

    set_seed(args.seed)
    print(f'Loading model: {args.model_name}', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, device_map='auto', torch_dtype=torch.bfloat16,
        attn_implementation='sdpa'
    )

    titles, passages = load_data(args.dataset, args.seed, args.T, chunk_id=0)
    print(f'Loaded {len(titles)} stories for {args.dataset}', flush=True)
    print(f'Eval points: {eval_points}', flush=True)
    print(f'Tuning: {tuning_stem}, lr={lr}', flush=True)

    if resume_from == 0:
        print('\n=== Evaluating base model (0 stories) ===', flush=True)
        t0 = time.time()
        scores = run_benchmarks(model, tokenizer)
        eval_time = time.time() - t0
        print(f'  Base model eval took {eval_time:.1f}s', flush=True)
        checkpoints.append({
            'stories_trained': 0,
            'eval_time': round(eval_time, 1),
            'scores': scores,
        })
        partial = {
            'config': vars(args) | {'lr': lr, 'eval_points': eval_points},
            'checkpoints': checkpoints,
            'train_losses': [],
            'train_epochs': [],
        }
        with open(output_file, 'w') as f:
            json.dump(partial, f, indent=2)
    else:
        print(f'Replaying training for stories 0-{resume_from-1}...', flush=True)
        for t in range(resume_from):
            set_seed(args.seed)
            model, _, _, _ = train_one_story(
                model, tokenizer, titles[t], passages[t],
                'instruct', args.dataset, args.tuning_mode,
                lr, args.max_epochs, args.lora_rank, args.lora_cl_mode,
            )
            if (t + 1) % 50 == 0:
                print(f'  Replayed {t+1}/{resume_from}', flush=True)
        print(f'Replay complete. Continuing from story {resume_from}.', flush=True)

    completed_eval_points = {cp['stories_trained'] for cp in checkpoints}

    for t in range(resume_from, len(titles)):
        print(f'\n  [{t+1}/{len(titles)}] Training: {titles[t][:60]}', flush=True)
        t0_train = time.time()
        model, loss, actual_ep, _ = train_one_story(
            model, tokenizer, titles[t], passages[t],
            'instruct', args.dataset, args.tuning_mode,
            lr, args.max_epochs, args.lora_rank, args.lora_cl_mode,
        )
        train_time = time.time() - t0_train
        train_losses.append(loss)
        train_epochs.append(actual_ep)
        print(f'    loss={loss:.4f} epochs={actual_ep} time={train_time:.1f}s', flush=True)

        stories_done = t + 1
        if stories_done in eval_set and stories_done not in completed_eval_points:
            print(f'\n=== Evaluating after {stories_done} stories ===', flush=True)
            t0 = time.time()
            scores = run_benchmarks(model, tokenizer)
            eval_time = time.time() - t0
            print(f'  Eval took {eval_time:.1f}s', flush=True)
            checkpoints.append({
                'stories_trained': stories_done,
                'eval_time': round(eval_time, 1),
                'scores': scores,
            })
            completed_eval_points.add(stories_done)

            partial = {
                'config': vars(args) | {'lr': lr, 'eval_points': eval_points},
                'train_losses': train_losses,
                'train_epochs': train_epochs,
                'checkpoints': checkpoints,
            }
            with open(output_file, 'w') as f:
                json.dump(partial, f, indent=2)
            print(f'  Saved partial results to {output_file}', flush=True)

    output = {
        'config': vars(args) | {'lr': lr, 'eval_points': eval_points},
        'train_losses': train_losses,
        'train_epochs': train_epochs,
        'checkpoints': checkpoints,
    }
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2)
    print(f'\nDone. Saved: {output_file}', flush=True)


if __name__ == '__main__':
    main()
