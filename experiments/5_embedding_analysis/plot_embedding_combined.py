"""
Combined embedding analysis figure (1×3).
Left: Retrieval accuracy (Question→Episode)
Middle: Episode–episode pairwise similarity histogram
Right: Question–episode correct vs distractor similarity
"""
import os
import sys

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, REPO_ROOT)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CACHE = os.path.join(REPO_ROOT, 'output', 'embedding_retrieval_cache.npz')
OUT_DIR = os.path.join(REPO_ROOT, 'output', 'figures', 'combined')
N_SWEEP = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
N_SEEDS = 50
KS = [1, 3, 5]

colors = {"wiki": "#2171b5", "character": "#cb181d"}
labels = {"wiki": "Wiki", "character": "Character"}
wiki_shades = {1: '#08306b', 3: '#2171b5', 5: '#6baed6'}
char_shades = {1: '#67000d', 3: '#cb181d', 5: '#fb6a4a'}


def topk_sweep(query_3d, story_emb, Ns, ks, seeds):
    N_total = story_emb.shape[0]
    results = {k: [] for k in ks}
    for N in Ns:
        if N > N_total:
            for k in ks:
                results[k].append(np.nan)
            continue
        accs = {k: [] for k in ks}
        trials = 1 if N == N_total else seeds
        for seed in range(trials):
            rng = np.random.RandomState(seed)
            idx = np.arange(N_total) if N == N_total else rng.choice(N_total, N, replace=False)
            s = story_emb[idx]
            q = query_3d[idx]
            sim = np.einsum("nqd,md->nqm", q, s)
            for k in ks:
                if k >= N:
                    accs[k].append(1.0)
                else:
                    topk = np.argsort(-sim, axis=2)[:, :, :k]
                    correct = np.arange(N).reshape(N, 1, 1)
                    accs[k].append(float(np.any(topk == correct, axis=2).mean()))
        for k in ks:
            results[k].append(np.mean(accs[k]))
    return results


data = np.load(CACHE)

# Compute retrieval sweep (question only, theme removed)
all_results = {}
for ds in ["wiki", "character"]:
    s = data[f"{ds}_s"]
    q = data[f"{ds}_q"]
    Ns = [n for n in N_SWEEP if n <= s.shape[0]]
    print(f"{ds}: computing Q→story sweep...", flush=True)
    q_res = topk_sweep(q, s, Ns, KS, N_SEEDS)
    all_results[ds] = {"question": q_res, "Ns": Ns}

fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))

# Panel A: Question → Episode retrieval accuracy
ax = axes[0]
ds_markers = {"wiki": "s", "character": "^"}
for ds, shades in [("wiki", wiki_shades), ("character", char_shades)]:
    Ns = all_results[ds]["Ns"]
    res = all_results[ds]["question"]
    ds_label = labels[ds]
    for k in KS:
        ax.plot(Ns, res[k], color=shades[k], ls='-', marker=ds_markers[ds],
                markersize=4, linewidth=1.8, label=f'{ds_label} top-{k}')

ax.set_xscale('log')
ax.set_xlabel('Number of candidate episodes', fontsize=12)
ax.set_ylabel('Routing Accuracy', fontsize=12)
ax.set_title('Question → Episode', fontsize=13)
ax.set_ylim(0, 1.05)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=7, ncol=2, loc='lower left')
ax.tick_params(labelsize=10)

# Panel B: Episode–episode pairwise similarity
ax = axes[1]
for ds in ["wiki", "character"]:
    s = data[f"{ds}_s"]
    sim = s @ s.T
    mask = ~np.eye(s.shape[0], dtype=bool)
    vals = sim[mask]
    ax.hist(vals, bins=100, alpha=0.6, color=colors[ds], label=labels[ds], density=True)
    ax.axvline(vals.mean(), color=colors[ds], ls='--', lw=1.5)

ax.set_xlabel('Cosine similarity', fontsize=11)
ax.set_ylabel('Density', fontsize=11)
ax.set_title('Episode–episode similarity', fontsize=12)
ax.legend(fontsize=9)
ax.tick_params(labelsize=9)

# Panel C: Correct vs distractor Q→S similarity
ax = axes[2]
for ds in ["wiki", "character"]:
    s = data[f"{ds}_s"]
    q = data[f"{ds}_q"]
    N, nq = q.shape[0], q.shape[1]
    sim_qs = np.einsum("nqd,md->nqm", q, s)

    correct = np.array([sim_qs[i, :, i] for i in range(N)]).flatten()

    distractor = np.zeros(N * nq)
    for i in range(N):
        s_i = sim_qs[i].copy()
        s_i[:, i] = -1
        distractor[i*nq:(i+1)*nq] = s_i.max(axis=1)

    ax.hist(correct, bins=80, alpha=0.5, color=colors[ds], density=True,
            label=f'{labels[ds]} correct pair')
    ax.hist(distractor, bins=80, alpha=0.3, color=colors[ds], density=True,
            histtype='step', linewidth=1.5, linestyle='--',
            label=f'{labels[ds]} best distractor')

ax.set_xlabel('Cosine similarity', fontsize=11)
ax.set_ylabel('Density', fontsize=11)
ax.set_title('Question–episode similarity', fontsize=12)
ax.legend(fontsize=6, loc='upper right')
ax.tick_params(labelsize=9)

# Panel labels
for i, ax in enumerate(axes):
    letter = chr(ord('A') + i)
    ax.text(-0.12, 1.15, letter, transform=ax.transAxes,
            fontsize=22, va='top')

plt.tight_layout()
os.makedirs(OUT_DIR, exist_ok=True)
out = os.path.join(OUT_DIR, 'embedding_combined.png')
plt.savefig(out, dpi=300, bbox_inches='tight')
plt.savefig(out.replace('.png', '.pdf'), bbox_inches='tight')
print(f"Saved to {out}")
