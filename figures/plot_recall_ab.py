#!/usr/bin/env python3
"""Two-panel recall figure: Text Prompt Recall (A) + Embedding Prompt Recall (B).

Extracted from plot_combined_recall_qa.py panels A and B.
"""
import json, glob, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

matplotlib.rcParams.update({
    'font.size': 13,
    'axes.labelsize': 14,
    'axes.titlesize': 15,
    'legend.fontsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, REPO_ROOT)

BASE = os.path.join(REPO_ROOT, 'output', 'results', 'CL')
CROSS_EVAL_BASE = os.path.join(REPO_ROOT, 'output', 'results', 'CL', 'cross_eval')
CROSS_EVAL_BS512 = os.path.join(REPO_ROOT, 'output', 'results', 'CL', 'cross_eval_bs512')
FIGURES_DIR = os.path.join(REPO_ROOT, 'figures', 'combined')
os.makedirs(FIGURES_DIR, exist_ok=True)

Ns = [1, 10, 100, 1000]

LORA_DIRS = {
    "wiki": {"emb": "ely_may20_emb_wiki_lora"},
    "character_new": {"emb": "ely_may20_emb_char_lora"},
}

DATASET_STYLES = {
    'wiki': {'color': '#377eb8', 'marker': 's', 'label': 'Wiki'},
    'character_new': {'color': '#E53935', 'marker': '^', 'label': 'Character'},
}


def get_gpt_score(gr):
    if gr.get('final_score') is not None:
        return gr['final_score']
    if gr.get('all_semantic_mean') is not None:
        return gr['all_semantic_mean']
    return None


def find_file(dir_path, n):
    pattern = os.path.join(dir_path, f"*stories{n}_tot{n}*", "dataset_*.json")
    files = glob.glob(pattern)
    return files[0] if files else None


def extract_best_epoch(data, result_key):
    results = data.get(result_key, [])
    epochs = data.get('epoch', list(range(len(results))))
    best_gpt = -1
    for epoch, stories in zip(epochs, results):
        gpts = [get_gpt_score(s.get('gpt_reconstruction', {})) for s in stories]
        gpts = [g for g in gpts if g is not None]
        mg = np.mean(gpts) if gpts else 0
        if mg > best_gpt:
            best_gpt = mg
    return best_gpt


def load_cross_eval_scores(dataset, n):
    dir_path = os.path.join(CROSS_EVAL_BASE, dataset)
    if n == 1000:
        pattern = os.path.join(dir_path, f"cross_eval_{dataset}_N{n}_s*_r2048_lr*_ep11.json")
    else:
        pattern = os.path.join(dir_path, f"cross_eval_{dataset}_N{n}_s*_r2048_lr*.json")
    files = sorted(glob.glob(pattern))
    theme_scores = []
    question_scores = []
    for f in files:
        data = json.load(open(f))
        for key, scores_list in [
            ('theme_recall_results', theme_scores),
            ('question_recall_results', question_scores),
        ]:
            results = data.get(key, [])
            if not results:
                continue
            last_epoch = results[-1]
            gpts = [get_gpt_score(s.get('gpt_reconstruction', {})) for s in last_epoch]
            gpts = [g for g in gpts if g is not None]
            if gpts:
                scores_list.append(np.mean(gpts))
    return {'theme': theme_scores, 'question': question_scores}


def load_bs512_scores(dataset):
    path = os.path.join(CROSS_EVAL_BS512, dataset,
                        f"cross_eval_{dataset}_N1000_s0_r2048_lr5e-05_ep30.json")
    if not os.path.exists(path):
        return {'theme': None, 'question': None}
    data = json.load(open(path))
    evals = data.get('epoch_evals', {}).get('30', {})
    result = {}
    for key_name, result_key in [('theme', 'theme_recall_results'),
                                  ('question', 'question_recall_results')]:
        results = evals.get(result_key, [])
        gpts = [get_gpt_score(s.get('gpt_reconstruction', {})) for s in results]
        gpts = [g for g in gpts if g is not None]
        if gpts:
            result[key_name] = np.mean(gpts)
        elif key_name == 'theme' and results:
            pr = np.mean([s.get('perfect_recall', False) for s in results])
            if pr > 0.99:
                result[key_name] = 1.0
            else:
                result[key_name] = None
        else:
            result[key_name] = None
    return result


# ── Panel B data: embedding recall (original bs=32) ──
panel_data = {'story_emb': {}, 'q_emb': {}}
for ds in ['wiki', 'character_new']:
    for panel_key, result_key in [
        ('story_emb', 'embedding_recall_results'),
        ('q_emb', 'question_embedding_recall_results'),
    ]:
        panel_data[panel_key][ds] = []
        dir_path = os.path.join(BASE, LORA_DIRS[ds]['emb'])
        for n in Ns:
            f = find_file(dir_path, n)
            if not f:
                panel_data[panel_key][ds].append(None)
                continue
            data = json.load(open(f))
            score = extract_best_epoch(data, result_key)
            panel_data[panel_key][ds].append(score)
            print(f"{panel_key}/{ds}/N={n}: {score:.4f}")

# ── Panel A data: cross-prompt generalization ──
cross_data = {}
for ds in ['wiki', 'character_new']:
    cross_data[ds] = {'theme_mean': [], 'theme_sem': [],
                      'question_mean': [], 'question_sem': []}
    bs512 = load_bs512_scores(ds)

    for n in Ns:
        if n == 1000:
            for eval_type in ['theme', 'question']:
                score = bs512.get(eval_type)
                if score is not None:
                    cross_data[ds][f'{eval_type}_mean'].append(score)
                    cross_data[ds][f'{eval_type}_sem'].append(0)
                    print(f"cross/{ds}/N={n}/{eval_type} (bs=512): {score:.4f}")
                else:
                    cross_data[ds][f'{eval_type}_mean'].append(None)
                    cross_data[ds][f'{eval_type}_sem'].append(None)
                    print(f"cross/{ds}/N={n}/{eval_type} (bs=512): MISSING")
        else:
            scores = load_cross_eval_scores(ds, n)
            for eval_type in ['theme', 'question']:
                s = scores[eval_type]
                if s:
                    cross_data[ds][f'{eval_type}_mean'].append(np.mean(s))
                    cross_data[ds][f'{eval_type}_sem'].append(
                        np.std(s) / np.sqrt(len(s)) if len(s) > 1 else 0)
                    print(f"cross/{ds}/N={n}/{eval_type}: "
                          f"{np.mean(s):.4f} ± {np.std(s)/np.sqrt(len(s)) if len(s)>1 else 0:.4f} "
                          f"(n={len(s)} chunks)")
                else:
                    cross_data[ds][f'{eval_type}_mean'].append(None)
                    cross_data[ds][f'{eval_type}_sem'].append(None)


# ── Plot: 2 panels ──
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

# Panel A: Text Prompt Recall
ax = axes[0]
for ds in ['wiki', 'character_new']:
    style = DATASET_STYLES[ds]
    cd = cross_data[ds]
    for eval_type, ls_style, suffix in [
        ('theme', '-', ' (theme→episode)'),
        ('question', '--', ' (question→episode)'),
    ]:
        means = cd[f'{eval_type}_mean']
        sems = cd[f'{eval_type}_sem']
        valid_ns = [n for n, v in zip(Ns, means) if v is not None]
        valid_means = [v for v in means if v is not None]
        valid_sems = [s for s, v in zip(sems, means) if v is not None]
        ax.errorbar(valid_ns, valid_means, yerr=valid_sems,
                     color=style['color'], marker=style['marker'],
                     ls=ls_style, lw=2, markersize=7, alpha=0.9,
                     capsize=3, label=style['label'] + suffix)

ax.set_xscale('log')
ax.set_xticks(Ns)
ax.set_xticklabels([str(n) for n in Ns])
ax.set_xlabel('Number of episodes')
ax.set_ylabel('Recall Judge Score')
ax.set_ylim(-0.02, 1.02)
ax.set_title('Text Prompt Recall')
ax.legend(loc='lower left', fontsize=7)
ax.grid(True, alpha=0.2)
ax.text(-0.06, 1.15, 'A', transform=ax.transAxes,
        fontsize=26, fontweight='normal', va='top')

# Panel B: Embedding Prompt Recall (original bs=32)
ax = axes[1]
for ds in ['wiki', 'character_new']:
    style = DATASET_STYLES[ds]
    for panel_key, ls_style, suffix in [
        ('story_emb', '-', ' (episode emb→episode)'),
        ('q_emb', '--', ' (question emb→episode)'),
    ]:
        vals = panel_data[panel_key][ds]
        valid_ns = [n for n, v in zip(Ns, vals) if v is not None]
        valid_vs = [v for v in vals if v is not None]
        ax.plot(valid_ns, valid_vs,
                color=style['color'], marker=style['marker'],
                ls=ls_style, lw=2, markersize=7, alpha=0.9,
                label=style['label'] + suffix)

ax.set_xscale('log')
ax.set_xticks(Ns)
ax.set_xticklabels([str(n) for n in Ns])
ax.set_xlabel('Number of episodes')
ax.set_ylabel('Recall Judge Score')
ax.set_ylim(-0.02, 1.02)
ax.set_title('Embedding Prompt Recall')
ax.legend(loc='lower left', fontsize=7)
ax.grid(True, alpha=0.2)
ax.text(-0.06, 1.15, 'B', transform=ax.transAxes,
        fontsize=26, fontweight='normal', va='top')

plt.tight_layout()

for ext in ['pdf', 'png']:
    path = os.path.join(FIGURES_DIR, f'recall_ab.{ext}')
    plt.savefig(path)
    print(f"Saved: {path}")
