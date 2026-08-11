"""
Figure: Embedding retrieval accuracy (top-1, top-3, top-5) vs number of candidate stories.
Panel A: Theme (title) → Story
Panel B: Question → Story
Each panel: wiki + character curves for top-1/3/5.
Uses Qwen3-Embedding-0.6B. Caches embeddings for reuse.
"""
import os, sys, pickle, time
import numpy as np

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, REPO_ROOT)

CACHE = os.path.join(REPO_ROOT, 'output', 'results', 'embedding_retrieval_cache.npz')
OUT_DIR = os.path.join(REPO_ROOT, 'figures', 'combined')
N_SWEEP = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
N_SEEDS = 50
KS = [1, 3, 5]


def compute_and_cache():
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer
    from utils.dataset_adapter import load_unified_dataset

    model_name = "Qwen/Qwen3-Embedding-0.6B"
    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    model = AutoModel.from_pretrained(model_name, torch_dtype=torch.bfloat16).cuda()
    model.eval()

    @torch.no_grad()
    def embed(texts, bs=64):
        out = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i+bs], padding=True, truncation=True,
                      max_length=8192, return_tensors="pt").to("cuda")
            h = model(**enc).last_hidden_state
            e = h[:, -1]
            e = F.normalize(e, p=2, dim=1)
            out.append(e.float().cpu().numpy())
            torch.cuda.empty_cache()
        return np.concatenate(out)

    arrays = {}
    for ds in ["wiki", "character"]:
        d = load_unified_dataset(ds)
        n = d["n_stories"]
        nq = d["n_qs_per_story"]
        np_ = d["n_paraphrases_per_story"]
        print(f"{ds}: {n} stories, {nq} qs/story, {np_} paraphrases/story", flush=True)

        t0 = time.time()
        s_emb = embed(d["passages"])
        print(f"  passages {s_emb.shape} ({time.time()-t0:.1f}s)", flush=True)

        t0 = time.time()
        q_emb = embed(d["qs_flat"]).reshape(n, nq, -1)
        print(f"  questions {q_emb.shape} ({time.time()-t0:.1f}s)", flush=True)

        t0 = time.time()
        t_emb = embed(d["themes"])
        print(f"  themes {t_emb.shape} ({time.time()-t0:.1f}s)", flush=True)

        arrays[f"{ds}_s"] = s_emb
        arrays[f"{ds}_q"] = q_emb
        arrays[f"{ds}_t"] = t_emb

    np.savez_compressed(CACHE, **arrays)
    print(f"Cached to {CACHE}")


def topk_sweep(query_3d, story_emb, Ns, ks, seeds):
    """query_3d: (N_total, n_per, D), story_emb: (N_total, D)."""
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


def make_figure():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    data = np.load(CACHE)

    all_results = {}
    for ds in ["wiki", "character"]:
        s = data[f"{ds}_s"]
        q = data[f"{ds}_q"]
        t = data[f"{ds}_t"]
        if t.ndim == 2:
            t = t[:, np.newaxis, :]
        Ns = [n for n in N_SWEEP if n <= s.shape[0]]
        print(f"{ds}: computing theme→story sweep...", flush=True)
        theme_res = topk_sweep(t, s, Ns, KS, N_SEEDS)
        print(f"{ds}: computing Q→story sweep...", flush=True)
        q_res = topk_sweep(q, s, Ns, KS, N_SEEDS)
        all_results[ds] = {"theme": theme_res, "question": q_res, "Ns": Ns}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    wiki_shades = {1: '#08306b', 3: '#2171b5', 5: '#6baed6'}
    char_shades = {1: '#67000d', 3: '#cb181d', 5: '#fb6a4a'}

    for panel_ax, query_type, title in [(ax1, "theme", "Theme → Story"),
                                         (ax2, "question", "Question → Story")]:
        for ds, shades in [("wiki", wiki_shades), ("character", char_shades)]:
            Ns = all_results[ds]["Ns"]
            res = all_results[ds][query_type]
            ds_label = "Wiki" if ds == "wiki" else "Character"
            for k in KS:
                panel_ax.plot(Ns, res[k], color=shades[k], ls='-', marker='o',
                              markersize=4, linewidth=1.8, label=f'{ds_label} top-{k}')

        panel_ax.set_xscale('log')
        panel_ax.set_xlabel('Number of candidate stories', fontsize=12)
        panel_ax.set_ylabel('Retrieval accuracy', fontsize=12)
        panel_ax.set_title(title, fontsize=13)
        panel_ax.set_ylim(0, 1.05)
        panel_ax.grid(True, alpha=0.3)
        panel_ax.legend(fontsize=7, ncol=2, loc='lower left')
        panel_ax.tick_params(labelsize=10)

    ax1.text(-0.12, 1.05, 'A', transform=ax1.transAxes, fontsize=20, va='top')
    ax2.text(-0.12, 1.05, 'B', transform=ax2.transAxes, fontsize=20, va='top')

    plt.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, 'embedding_retrieval.png')
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.savefig(out.replace('.png', '.pdf'), bbox_inches='tight')
    print(f"Saved to {out}")


if __name__ == '__main__':
    if not os.path.exists(CACHE):
        compute_and_cache()
    else:
        print(f"Using cached embeddings from {CACHE}")
    make_figure()
