"""
Plot question-based recall judge score as a function of retrieval pool size N.
Same style as recall_sweep.py but using question embeddings for retrieval.
"""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, sys

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, REPO_ROOT)

RESULTS_DIR = os.path.join(REPO_ROOT, 'output', 'results', 'MEGa_masked', 'recall_sweep')
OUT_DIR = os.path.join(REPO_ROOT, 'output', 'figures')

colors = {"wiki": "#2171b5", "character": "#cb181d"}
labels = {"wiki": "Wiki", "character": "Character"}

fig, ax = plt.subplots(1, 1, figsize=(6, 4))

for ds in ["wiki", "character"]:
    with open(f"{RESULTS_DIR}/{ds}_question_recall_sweep_results.json") as f:
        results = json.load(f)

    Ns = sorted(int(k) for k in results.keys())
    means = [results[str(n)]["mean"] for n in Ns]

    ax.plot(Ns, means, 'o-', color=colors[ds], linewidth=2, markersize=6, label=labels[ds])

ax.set_xscale('log')
ax.set_xlabel('Number of Episodes', fontsize=12)
ax.set_ylabel('Recall Judge Score', fontsize=12)
ax.set_ylim(0, 1.05)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=11)
ax.tick_params(labelsize=10)

plt.tight_layout()
os.makedirs(OUT_DIR, exist_ok=True)
out_path = f"{OUT_DIR}/question_recall_sweep.png"
plt.savefig(out_path, dpi=300, bbox_inches='tight')
plt.savefig(out_path.replace('.png', '.pdf'), bbox_inches='tight')
print(f"Saved to {out_path}")
