"""
Combined figure: Panel A = iRAG QA pipeline diagram, Panel B = Direct QA, Panel C = iRAG QA.

The datasets have been pre-filtered to exclude questions the base model can already
answer and questions where iRAG N=1 retrieval fails.
"""
import json, glob, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.image import imread

matplotlib.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# --- Paths ---
REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, REPO_ROOT)

EVAL_DIR = os.path.join(REPO_ROOT, 'output', 'results', 'MEGa_masked', 'eval', 'judged')
CHAR_JUDGED_DIR = os.path.join(REPO_ROOT, 'output', 'results', 'MEGa_masked', 'eval_prompt_G_full', 'judged_maxlenient_v2')
DIAGRAM_PATH = os.path.join(REPO_ROOT, 'figures', 'combined', 'iRAG_QA.png')

# Load the filtered dataset questions for matching
with open(os.path.join(REPO_ROOT, 'data', 'wiki_dataset.json')) as f:
    _wiki_ds = json.load(f)
valid_wiki = set(q for entry in _wiki_ds for q, _ in entry['qa'])
with open(os.path.join(REPO_ROOT, 'data', 'character_dataset.json')) as f:
    _char_ds = json.load(f)
valid_char = set(qa['question'] for s in _char_ds['stories'] for qa in s['qa_pairs'])
print(f"Valid questions: {len(valid_char)} char, {len(valid_wiki)} wiki")

N_values = [1, 10, 100, 1000]

# --- Retrieval accuracy (top-1) at each N ---
char_retrieval = [1.0000, 0.9921, 0.9551, 0.8532]
wiki_retrieval = [1.0000, 1.0000, 0.9993, 0.9943]


# --- N=1 QA accuracy (Prompt G + binary judge) ---
# Char: computed from eval_prompt_G_full/judged_maxlenient_v2 (1000 chunks, 10k QA)
files = sorted(glob.glob(os.path.join(CHAR_JUDGED_DIR, "char_n1_chunk*_judged.json")))
_seen = {}
for fp in files:
    with open(fp) as fh:
        d = json.load(fh)
    for s in d['samples']:
        q = s['question']
        if q not in _seen:
            _seen[q] = s
_filt = {q: s for q, s in _seen.items() if q in valid_char}
char_n1_qa = sum(1 for s in _filt.values() if s.get('irag_judge') == 1.0) / len(_filt)
print(f"Char N=1 QA: {char_n1_qa:.4f} ({len(_filt)} Qs)")

# Wiki
_seen_w = {}
for fp in glob.glob(os.path.join(EVAL_DIR, "wiki_n1_chunk*_judged.json")):
    with open(fp) as fh:
        d = json.load(fh)
    for s in d['samples']:
        q = s['question']
        if q not in _seen_w:
            _seen_w[q] = s
_filt_w = {q: s for q, s in _seen_w.items() if q in valid_wiki}
wiki_n1_qa = sum(1 for s in _filt_w.values() if s.get('irag_judge') == 1.0) / len(_filt_w)
print(f"Wiki N=1 QA: {wiki_n1_qa:.4f} ({len(_filt_w)} Qs)")

# Estimated iRAG accuracy = N=1 acc × retrieval acc
char_irag = [char_n1_qa * r for r in char_retrieval]
wiki_irag = [wiki_n1_qa * r for r in wiki_retrieval]


# --- Direct QA accuracy ---
def load_direct_qa(ds_prefix, valid_set):
    results = []
    for n in N_values:
        files = glob.glob(os.path.join(EVAL_DIR, f"{ds_prefix}_n{n}_*_judged.json"))
        seen = {}
        for fp in files:
            with open(fp) as fh:
                d = json.load(fh)
            for s in d['samples']:
                q = s['question']
                if q not in seen:
                    seen[q] = s
        filt = {q: s for q, s in seen.items() if q in valid_set}
        n_correct = sum(1 for s in filt.values() if s.get('direct_judge') in (1, '1'))
        acc = n_correct / len(filt) if filt else 0
        results.append(acc)
    return results

char_direct = load_direct_qa('char', valid_char)
wiki_direct = load_direct_qa('wiki', valid_wiki)
print(f"Char direct QA: {[f'{x:.4f}' for x in char_direct]}")
print(f"Wiki direct QA: {[f'{x:.4f}' for x in wiki_direct]}")


# --- Load diagram ---
diagram = imread(DIAGRAM_PATH)
diag_h, diag_w = diagram.shape[:2]
diag_aspect = diag_h / diag_w

# --- Build combined figure ---
fig_width = 11
diag_height = fig_width * diag_aspect * 1.1
plot_height = 4
total_height = diag_height + plot_height + 1.2

fig = plt.figure(figsize=(fig_width, total_height))
gs = gridspec.GridSpec(2, 2, figure=fig,
                       height_ratios=[diag_height, plot_height],
                       hspace=0.4, wspace=0.3)

# Panel A: diagram spanning both columns
ax_diag = fig.add_subplot(gs[0, :])
ax_diag.imshow(diagram)
ax_diag.axis('off')
ax_diag.text(-0.06, 1.15, 'A', transform=ax_diag.transAxes,
             fontsize=22, fontweight='normal', va='top')

# Panel B: Direct QA (no retrieval)
ax1 = fig.add_subplot(gs[1, 0])
ax1.plot(N_values, [x * 100 for x in wiki_direct], 's-', color='#2171b5',
         linewidth=2, markersize=7, label='Wiki')
ax1.plot(N_values, [x * 100 for x in char_direct], 'o-', color='#cb181d',
         linewidth=2, markersize=7, label='Character')
ax1.set_xscale('log')
ax1.set_xticks(N_values)
ax1.set_xticklabels([str(n) for n in N_values])
ax1.set_xlabel('Number of episodes (N)')
ax1.set_ylabel('QA accuracy (%)')
ax1.set_title('Direct QA')
ax1.set_ylim(0, 105)
ax1.legend(loc='upper left')
ax1.grid(True, alpha=0.3)
ax1.text(-0.06, 1.15, 'B', transform=ax1.transAxes,
         fontsize=22, fontweight='normal', va='top')

# Panel C: iRAG (with retrieval)
ax2 = fig.add_subplot(gs[1, 1])
ax2.plot(N_values, [x * 100 for x in wiki_irag], 's-', color='#2171b5',
         linewidth=2, markersize=7)
ax2.plot(N_values, [x * 100 for x in char_irag], 'o-', color='#cb181d',
         linewidth=2, markersize=7)
ax2.set_xscale('log')
ax2.set_xticks(N_values)
ax2.set_xticklabels([str(n) for n in N_values])
ax2.set_xlabel('Number of episodes (N)')
ax2.set_ylabel('QA accuracy (%)')
ax2.set_title('iRAG QA')
ax2.set_ylim(0, 105)
ax2.grid(True, alpha=0.3)
ax2.text(-0.06, 1.15, 'C', transform=ax2.transAxes,
         fontsize=22, fontweight='normal', va='top')

out_dir = os.path.join(REPO_ROOT, 'figures', 'combined') + '/'
os.makedirs(out_dir, exist_ok=True)
for ext in ['png', 'pdf']:
    fig.savefig(f'{out_dir}irag_accuracy.{ext}')
    print(f'Saved {out_dir}irag_accuracy.{ext}')

plt.close(fig)
