#!/usr/bin/env python3
"""Combined figure with 4 panels: A=diagram, B=N=1 QA, C=N=1000 CL QA, D=Retention.
Based on plot_qa_accuracy_consolidation_combined.py, adds N=1 consolidation panel.
"""
import json, glob, os, sys, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.image import imread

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

RESCORED_BASE = os.path.join(REPO_ROOT, 'output', 'results', 'CL', 'ely_rescored_v2')
N1_BASE = os.path.join(REPO_ROOT, 'output', 'results', 'CL', 'N1_consolidation')
DEGRAD_DIR = os.path.join(REPO_ROOT, 'output', 'results', 'CL', 'degradation')
FIGURES_DIR = os.path.join(REPO_ROOT, 'figures', 'combined')
DIAGRAM_PATH = os.path.join(FIGURES_DIR, 'consolidation_direct_QA.png')

# Load valid questions from pre-filtered datasets
with open(os.path.join(REPO_ROOT, 'data', 'wiki_dataset.json')) as f:
    _wiki_ds = json.load(f)
with open(os.path.join(REPO_ROOT, 'data', 'character_dataset.json')) as f:
    _char_ds = json.load(f)
VALID_QUESTIONS = {
    'wiki': set(q for entry in _wiki_ds for q, _ in entry['qa']),
    'character_new': set(qa['question'] for s in _char_ds['stories'] for qa in s['qa_pairs']),
}

METHODS = [
    ('condA', 'No\nAugmentation'),
    ('condB', 'Paraphrase'),
    ('condD', 'Masked\nFine-tuning'),
]
DATASETS_QA = [
    ('wiki_lora', 'wiki', 'Wiki', '#377eb8'),
    ('char_lora', 'character_new', 'Character', '#E53935'),
]
BENCHMARKS = ['winogrande', 'hellaswag', 'mmlu']


def count_sentences(text):
    sents = re.split(r'(?<=[.!?])\s+', text.strip())
    return len([s for s in sents if s.strip()])


def get_best_1sent_acc(rescored_dir, cond, force_epoch=None, valid_questions=None):
    files = glob.glob(os.path.join(rescored_dir, f"{cond}_*_rescored_v2.json"))
    if not files:
        return None
    data = json.load(open(files[0]))
    epochs = data.get('QA_results', [])
    best = -1
    for ei, ep in enumerate(epochs):
        if ep is None:
            continue
        if force_epoch is not None and ei != force_epoch:
            continue
        if valid_questions:
            ep = [s for s in ep if s['question'] in valid_questions]
        n = len(ep)
        if n == 0:
            continue
        acc = sum(1 for s in ep
                  if s.get('qa_score') == 1
                  and count_sentences(s['generated_answer']) <= 1) / n
        if acc > best:
            best = acc
    return best if best >= 0 else None


def get_n1_accuracy(cond, dataset, valid_questions=None):
    """Load N=1 consolidation results from task_* directories.
    Prefers full training files over epoch_sweep files.
    Reads all files in each task dir to collect all scored entries.
    """
    result_dir = os.path.join(N1_BASE, cond, dataset)
    task_dirs = sorted(glob.glob(os.path.join(result_dir, "task_*")))
    if not task_dirs:
        return None

    total = 0
    correct = 0
    for task_dir in task_dirs:
        all_files = glob.glob(os.path.join(task_dir, "dataset_*.json"))
        # Prefer full training files (no epoch_sweep in name)
        full_files = [f for f in all_files if 'epoch_sweep' not in f]
        files_to_read = full_files if full_files else all_files
        for fpath in files_to_read:
            data = json.load(open(fpath))
            for si, ep, qa_list in zip(data['start_index'], data['epoch'], data['QA_results']):
                for item in qa_list:
                    score = item.get('qa_score')
                    if score is None:
                        continue
                    q = item['question']
                    if valid_questions and q not in valid_questions:
                        continue
                    total += 1
                    gen = item.get('generated_answer', '')
                    if score == 1.0 and count_sentences(gen) <= 1:
                        correct += 1

    return correct / total if total > 0 else None


def load_scores(path):
    if not os.path.exists(path):
        return None
    data = json.load(open(path))
    scores = data.get('scores', {})
    result = {}
    for bm in BENCHMARKS:
        s = scores.get(bm, {})
        val = s.get('primary_metric')
        if val is not None:
            result[bm] = val
    return result if result else None


def normalized_fraction(scores_dict, base_dict):
    if not scores_dict or not base_dict:
        return None
    ratios = []
    for bm in BENCHMARKS:
        if bm in scores_dict and bm in base_dict and base_dict[bm] > 0:
            ratios.append(scores_dict[bm] / base_dict[bm])
    return np.mean(ratios) if ratios else None


# ---- Load data ----

# Panel B: N=1 consolidation
n1_accs = {}
for _, ds_key, ds_label, _ in DATASETS_QA:
    valid = VALID_QUESTIONS.get(ds_key, set())
    n1_accs[ds_label] = []
    for cond, _ in METHODS:
        acc = get_n1_accuracy(cond, ds_key, valid_questions=valid)
        n1_accs[ds_label].append(acc)
        print(f"  N=1 {cond}/{ds_key}: {acc*100:.1f}%" if acc else f"  N=1 {cond}/{ds_key}: None")

# Panel C: N=1000 CL (existing)
cl_accs = {}
for ds_suffix, ds_key, ds_label, _ in DATASETS_QA:
    rescored_dir = os.path.join(RESCORED_BASE, ds_suffix)
    valid = VALID_QUESTIONS.get(ds_key, set())
    cl_accs[ds_label] = []
    for cond, method_label in METHODS:
        force_ep = 0 if cond == 'condB' else None
        acc = get_best_1sent_acc(rescored_dir, cond, force_epoch=force_ep, valid_questions=valid)
        cl_accs[ds_label].append(acc)

# Panel D: Base capability retention
base_scores = load_scores(os.path.join(DEGRAD_DIR, "base_model_degradation.json"))
qa_means = {}
for _, ds, ds_label, _ in DATASETS_QA:
    qa_means[ds_label] = []
    for cond, method_label in METHODS:
        path = os.path.join(DEGRAD_DIR, "direct_qa_fixed",
                            f"degradation_{cond}_{ds}.json")
        scores = load_scores(path)
        frac = normalized_fraction(scores, base_scores)
        qa_means[ds_label].append(frac)

# Load diagram
diagram = imread(DIAGRAM_PATH)
diag_h, diag_w = diagram.shape[:2]
diag_aspect = diag_h / diag_w

# ---- Build figure ----
fig_width = 15
diag_height = fig_width * diag_aspect * 0.35
plot_height = 4.0
total_height = diag_height + plot_height + 1.0

fig = plt.figure(figsize=(fig_width, total_height))
gs = gridspec.GridSpec(2, 3, figure=fig,
                       height_ratios=[diag_height, plot_height],
                       hspace=0.4, wspace=0.35)

# Panel A: diagram (spans all 3 columns)
ax_diag = fig.add_subplot(gs[0, :])
ax_diag.imshow(diagram)
ax_diag.axis('off')
ax_diag.text(-0.04, 1.15, 'A', transform=ax_diag.transAxes,
             fontsize=26, fontweight='normal', va='top')

x = np.arange(len(METHODS))
width = 0.32

# Panel B: N=1 QA Accuracy
ax_b = fig.add_subplot(gs[1, 0])
for i, (_, _, ds_label, color) in enumerate(DATASETS_QA):
    vals = [v * 100 if v is not None else 0 for v in n1_accs[ds_label]]
    offset = (i - 0.5) * width
    bars = ax_b.bar(x + offset, vals, width, label=ds_label, color=color,
                    alpha=0.85, edgecolor='white', linewidth=0.5)
    for bar, v in zip(bars, vals):
        if v > 0:
            ax_b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                      f'{v:.0f}', ha='center', va='bottom', fontsize=8)
ax_b.set_ylabel('QA Accuracy (%)')
ax_b.set_xticks(x)
ax_b.set_xticklabels([m[1] for m in METHODS], fontsize=12)
ax_b.set_ylim(0, 100)
ax_b.set_title('N=1 Direct QA')
ax_b.legend(loc='upper left', fontsize=9)
ax_b.grid(True, axis='y', alpha=0.2)
ax_b.text(-0.06, 1.15, 'B', transform=ax_b.transAxes,
          fontsize=26, fontweight='normal', va='top')

# Panel C: N=1000 CL QA Accuracy (was Panel B)
ax_c = fig.add_subplot(gs[1, 1])
for i, (_, _, ds_label, color) in enumerate(DATASETS_QA):
    vals = [v * 100 if v is not None else 0 for v in cl_accs[ds_label]]
    offset = (i - 0.5) * width
    bars = ax_c.bar(x + offset, vals, width, label=ds_label, color=color,
                    alpha=0.85, edgecolor='white', linewidth=0.5)
    for bar, v in zip(bars, vals):
        if v > 0:
            ax_c.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                      f'{v:.0f}', ha='center', va='bottom', fontsize=8)
ax_c.set_ylabel('QA Accuracy (%)')
ax_c.set_xticks(x)
ax_c.set_xticklabels([m[1] for m in METHODS], fontsize=12)
ax_c.set_ylim(0, 100)
ax_c.set_title('N=1000 Direct QA')
ax_c.grid(True, axis='y', alpha=0.2)
ax_c.text(-0.06, 1.15, 'C', transform=ax_c.transAxes,
          fontsize=26, fontweight='normal', va='top')

# Panel D: Base Capability Retention (was Panel C)
ax_d = fig.add_subplot(gs[1, 2])
for i, (_, _, ds_label, color) in enumerate(DATASETS_QA):
    vals = qa_means[ds_label]
    offset = (i - 0.5) * width
    bars = ax_d.bar(x + offset, vals, width, label=ds_label, color=color,
                    alpha=0.85, edgecolor='white', linewidth=0.5)
    for bar, v in zip(bars, vals):
        if v is not None:
            ax_d.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                      f'{v:.2f}', ha='center', va='bottom', fontsize=8)
ax_d.set_ylabel('Fraction of Base Capability')
ax_d.set_xticks(x)
ax_d.set_xticklabels([m[1] for m in METHODS], fontsize=12)
ax_d.set_ylim(0, 1.05)
ax_d.set_title('Base Capability Retention')
ax_d.grid(True, axis='y', alpha=0.2)
ax_d.text(-0.06, 1.15, 'D', transform=ax_d.transAxes,
          fontsize=26, fontweight='normal', va='top')

for ext in ['pdf', 'png']:
    path = os.path.join(FIGURES_DIR, f'qa_accuracy_consolidation.{ext}')
    plt.savefig(path)
    print(f"Saved: {path}")
plt.close()
