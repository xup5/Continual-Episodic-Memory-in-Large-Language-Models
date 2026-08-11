#!/usr/bin/env python3
"""Combined figure: Direct QA Accuracy + Direct QA Consolidation (N=1000).

Panel A: Schematic (query -> consolidated LLM -> answer)
Panel B: Direct QA Accuracy
Panel C: Base Capability Retention

"No Augmentation" condition uses embedding recall (N=1000, r=2048) results.
"""
import json, glob, os, sys, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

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
DEGRAD_DIR = os.path.join(REPO_ROOT, 'output', 'results', 'CL', 'degradation')
FIGURES_DIR = os.path.join(REPO_ROOT, 'figures', 'combined')
os.makedirs(FIGURES_DIR, exist_ok=True)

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
    ('condC', 'Knowledge\nInstruct'),
    ('condD', 'Masked\nFine-tuning'),
]

EMB_RECALL_QA_BASE = os.path.join(REPO_ROOT, 'output', 'results', 'CL', 'emb_recall_qa')
EMB_RECALL_EPOCHS = [6, 13, 20, 27, 34, 41]
EMB_RECALL_DEGRAD_DIR = os.path.join(DEGRAD_DIR, "embedding_lora")

DATASETS_QA = [
    ('wiki_lora', 'wiki', 'Wiki', '#377eb8'),
    ('char_lora', 'character_new', 'Character', '#E53935'),
]
BENCHMARKS = ['winogrande', 'hellaswag', 'mmlu']


# ── Helpers ──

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

def get_emb_recall_best_1sent_acc(ds_key, valid_questions=None):
    ds_dir = os.path.join(EMB_RECALL_QA_BASE, ds_key)
    best = -1
    for ep in EMB_RECALL_EPOCHS:
        path = os.path.join(ds_dir, f"dqa_epoch{ep}_judged.json")
        if not os.path.exists(path):
            continue
        data = json.load(open(path))
        results = data.get('qa_results', [])
        scored = [r for r in results if r.get('qa_score') is not None]
        if valid_questions:
            scored = [r for r in scored if r['question'] in valid_questions]
        n = len(scored)
        if n == 0:
            continue
        acc = sum(1 for s in scored
                  if s.get('qa_score') == 1
                  and count_sentences(s['generated_answer']) <= 1) / n
        if acc > best:
            best = acc
    return best if best >= 0 else None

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


# ── Load data ──

# Panel B: QA accuracy (condA = embedding recall)
accs = {}
for ds_suffix, ds_key, ds_label, _ in DATASETS_QA:
    rescored_dir = os.path.join(RESCORED_BASE, ds_suffix)
    valid = VALID_QUESTIONS.get(ds_key, set())
    accs[ds_label] = []
    for cond, method_label in METHODS:
        if cond == 'condA':
            acc = get_emb_recall_best_1sent_acc(ds_key, valid_questions=valid)
        else:
            force_ep = 0 if cond == 'condB' else None
            acc = get_best_1sent_acc(rescored_dir, cond, force_epoch=force_ep, valid_questions=valid)
        accs[ds_label].append(acc)
        print(f"QA/{ds_label}/{method_label}: {acc:.4f}" if acc else f"QA/{ds_label}/{method_label}: MISSING")

# Panel C: consolidation (condA = embedding recall degradation)
base_scores = load_scores(os.path.join(DEGRAD_DIR, "base_model_degradation.json"))
print(f"Base model: {base_scores}")

qa_means = {}
for _, ds, ds_label, _ in DATASETS_QA:
    qa_means[ds_label] = []
    for cond, method_label in METHODS:
        if cond == 'condA':
            # Use epoch-matched files (ep6 wiki, ep13 char) to match Panel B's QA epochs
            epoch_suffix = {
                'wiki': '_epoch6',
                'character_new': '_epoch13',
            }
            path = os.path.join(EMB_RECALL_DEGRAD_DIR,
                                f"degradation_{ds}_N1000{epoch_suffix.get(ds, '')}.json")
        else:
            path = os.path.join(DEGRAD_DIR, "direct_qa_fixed",
                                f"degradation_{cond}_{ds}.json")
        scores = load_scores(path)
        frac = normalized_fraction(scores, base_scores)
        qa_means[ds_label].append(frac)
        print(f"Consol/{ds_label}/{method_label}: {frac:.4f}" if frac else f"Consol/{ds_label}/{method_label}: MISSING")


# ── Plot: 3 panels (A schematic, B bars, C bars) ──

fig = plt.figure(figsize=(11, 6.5))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 2.2], hspace=0.35, wspace=0.35)

# Panel A: Schematic (load from pre-made image)
ax_a = fig.add_subplot(gs[0, :])
ax_a.axis('off')
panel_a_img = mpimg.imread(os.path.join(FIGURES_DIR, "consolidation_direct_QA.png"))
ax_a.imshow(panel_a_img, aspect='equal')
ax_a.text(-0.02, 1.1, 'A', transform=ax_a.transAxes,
          fontsize=26, fontweight='normal', va='top')

# Panel B: Direct QA Accuracy
ax_b = fig.add_subplot(gs[1, 0])
x = np.arange(len(METHODS))
width = 0.32
for i, (_, _, ds_label, color) in enumerate(DATASETS_QA):
    vals = [v * 100 if v is not None else None for v in accs[ds_label]]
    offset = (i - 0.5) * width
    bars = ax_b.bar(x + offset, vals, width, label=ds_label, color=color,
                    alpha=0.85, edgecolor='white', linewidth=0.5)
    for bar, v in zip(bars, vals):
        if v is not None:
            ax_b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                      f'{v:.0f}', ha='center', va='bottom', fontsize=8)
ax_b.set_ylabel('QA Accuracy (%)')
ax_b.set_xticks(x)
ax_b.set_xticklabels([m[1] for m in METHODS], fontsize=10)
ax_b.set_ylim(0, 100)
ax_b.set_title('Direct QA Accuracy')
ax_b.legend(loc='upper left', fontsize=9)
ax_b.grid(True, axis='y', alpha=0.2)
ax_b.text(-0.06, 1.15, 'B', transform=ax_b.transAxes,
          fontsize=26, fontweight='normal', va='top')

# Panel C: Base Capability Retention
ax_c = fig.add_subplot(gs[1, 1])
for i, (_, _, ds_label, color) in enumerate(DATASETS_QA):
    vals = qa_means[ds_label]
    offset = (i - 0.5) * width
    bars = ax_c.bar(x + offset, vals, width, label=ds_label, color=color,
                    alpha=0.85, edgecolor='white', linewidth=0.5)
    for bar, v in zip(bars, vals):
        if v is not None:
            ax_c.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                      f'{v:.2f}', ha='center', va='bottom', fontsize=8)
ax_c.set_ylabel('Fraction of Base Capability')
ax_c.set_xticks(x)
ax_c.set_xticklabels([m[1] for m in METHODS], fontsize=10)
ax_c.set_ylim(0, 1.05)
ax_c.set_title('Base Capability Retention')
ax_c.grid(True, axis='y', alpha=0.2)
ax_c.text(-0.06, 1.15, 'C', transform=ax_c.transAxes,
          fontsize=26, fontweight='normal', va='top')

for ext in ['pdf', 'png']:
    path = os.path.join(FIGURES_DIR, f'qa_accuracy_consolidation.{ext}')
    plt.savefig(path)
    print(f"Saved: {path}")
