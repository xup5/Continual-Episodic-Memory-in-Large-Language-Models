#!/usr/bin/env python3
"""
Combined figure: 4 panels
Row 1: Panel A = consolidation recall diagram (full width, larger)
Row 2: Panel B = episode embedding recall, Panel C = story embedding accuracy, Panel D = degradation
"""
import json, glob, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.image import imread

matplotlib.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 8,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, REPO_ROOT)

FIGURES_DIR = os.path.join(REPO_ROOT, 'figures', 'combined')
DIAGRAM_PATH = os.path.join(FIGURES_DIR, 'consolidation_recall.png')
BASE = os.path.join(REPO_ROOT, 'output', 'results', 'CL')

Ns = [1, 10, 100, 1000]
LORA_DIRS = {
    "wiki": {"emb": "ely_may20_emb_wiki_lora"},
    "character_new": {"emb": "ely_may20_emb_char_lora"},
}

ROUTING_TOP1 = {
    'wiki': [1.0000, 1.0000, 0.9993, 0.9943],
    'character_new': [1.0000, 0.9921, 0.9551, 0.8532],
}

# Config B (lr=5e-6, r=2048) Avg4 retention at convergence epoch
# Verified from findings.md (2026-06-13)
RETENTION = {
    'wiki': [1.003, 0.987, 0.984, 0.965],
    'character_new': [1.000, 0.987, 0.990, 0.992],
}

STYLES = {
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
    best_gpt = -1
    for stories in results:
        gpts = [get_gpt_score(s.get('gpt_reconstruction', {})) for s in stories]
        gpts = [g for g in gpts if g is not None]
        mg = np.mean(gpts) if gpts else 0
        if mg > best_gpt:
            best_gpt = mg
    return best_gpt


# Load episode embedding recall data
story_emb_data = {}
for ds in ['wiki', 'character_new']:
    story_emb_data[ds] = []
    dir_path = os.path.join(BASE, LORA_DIRS[ds]['emb'])
    for n in Ns:
        f = find_file(dir_path, n)
        if not f:
            story_emb_data[ds].append(None)
            continue
        data = json.load(open(f))
        score = extract_best_epoch(data, 'embedding_recall_results')
        story_emb_data[ds].append(score)
        print(f"episode_emb/{ds}/N={n}: {score:.4f}")

# Compute routing-based curve: episode_emb_recall x top1_routing_accuracy
routing_based_data = {}
for ds in ['wiki', 'character_new']:
    routing_based_data[ds] = []
    for i, n in enumerate(Ns):
        emb_recall = story_emb_data[ds][i]
        routing_acc = ROUTING_TOP1[ds][i]
        if emb_recall is not None:
            val = emb_recall * routing_acc
            routing_based_data[ds].append(val)
            print(f"routing/{ds}/N={n}: {emb_recall:.4f} x {routing_acc:.4f} = {val:.4f}")
        else:
            routing_based_data[ds].append(None)

# Load diagram
diagram = imread(DIAGRAM_PATH)
diag_h, diag_w = diagram.shape[:2]
diag_aspect = diag_h / diag_w

# Build figure
fig = plt.figure(figsize=(12, 6.5))
gs = gridspec.GridSpec(2, 3, figure=fig,
                       height_ratios=[1.2, 1.6],
                       hspace=0.35, wspace=0.35)

# --- Panel A: diagram (spans all 3 columns) ---
ax_a = fig.add_subplot(gs[0, :])
ax_a.imshow(diagram)
ax_a.axis('off')
ax_a.text(-0.02, 1.15, 'A', transform=ax_a.transAxes,
          fontsize=22, fontweight='normal', va='top')

# --- Panel B: Episode Embedding Recall ---
ax_b = fig.add_subplot(gs[1, 0])
for ds in ['wiki', 'character_new']:
    s = STYLES[ds]
    vals = story_emb_data[ds]
    ns = [n for n, v in zip(Ns, vals) if v is not None]
    vs = [v for v in vals if v is not None]
    ax_b.plot(ns, vs, color=s['color'], marker=s['marker'],
              ls='-', lw=2, markersize=8, label=s['label'])

ax_b.set_xscale('log')
ax_b.set_xticks(Ns)
ax_b.set_xticklabels([str(n) for n in Ns])
ax_b.set_xlabel('Number of episodes')
ax_b.set_ylabel('Recall Judge Score')
ax_b.set_ylim(0, 1.05)
ax_b.set_title('Recall from\nEpisode Embedding')
ax_b.legend(loc='lower left', fontsize=8)
ax_b.grid(True, alpha=0.2)
ax_b.text(-0.15, 1.12, 'B', transform=ax_b.transAxes,
          fontsize=22, fontweight='normal', va='top')

# --- Panel C: Story Embedding Accuracy (routing-based) ---
ax_c = fig.add_subplot(gs[1, 1])
for ds in ['wiki', 'character_new']:
    s = STYLES[ds]
    vals = routing_based_data[ds]
    ns = [n for n, v in zip(Ns, vals) if v is not None]
    vs = [v for v in vals if v is not None]
    ax_c.plot(ns, vs, color=s['color'], marker=s['marker'],
              ls='-', lw=2, markersize=8, label=s['label'])

ax_c.set_xscale('log')
ax_c.set_xticks(Ns)
ax_c.set_xticklabels([str(n) for n in Ns])
ax_c.set_xlabel('Number of episodes')
ax_c.set_ylabel('Recall Judge Score')
ax_c.set_ylim(0, 1.05)
ax_c.set_title('Recall from\nQuestion Embedding')
ax_c.grid(True, alpha=0.2)
ax_c.text(-0.15, 1.12, 'C', transform=ax_c.transAxes,
          fontsize=22, fontweight='normal', va='top')

# --- Panel D: Base Model Retention ---
ax_d = fig.add_subplot(gs[1, 2])
for ds in ['wiki', 'character_new']:
    s = STYLES[ds]
    vals = RETENTION[ds]
    ax_d.plot(Ns, vals, color=s['color'], marker=s['marker'],
              ls='-', lw=2, markersize=8, label=s['label'])

ax_d.set_xscale('log')
ax_d.set_xticks(Ns)
ax_d.set_xticklabels([str(n) for n in Ns])
ax_d.set_xlabel('Number of episodes')
ax_d.set_ylabel('Base model retention')
ax_d.set_ylim(0, 1.05)
ax_d.axhline(y=1.0, color='gray', ls='--', lw=0.8, alpha=0.5)
ax_d.set_title('Base Capability Retention')
ax_d.grid(True, alpha=0.2)
ax_d.text(-0.15, 1.12, 'D', transform=ax_d.transAxes,
          fontsize=22, fontweight='normal', va='top')

for ext in ['pdf', 'png']:
    path = os.path.join(FIGURES_DIR, f'batch_recall_emb_v3.{ext}')
    plt.savefig(path)
    print(f"Saved: {path}")
plt.close()
