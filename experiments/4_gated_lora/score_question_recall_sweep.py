"""
Question-based recall sweep: measure recall quality when using question
embeddings (instead of theme embeddings) for adapter retrieval.

For correct retrieval: score = 1.0
For wrong retrieval (question about story i → adapter j): judge passage[i] vs passage[j]

Reuses existing wrong-pair scores from theme-based sweep when available.

Usage: python score_question_recall_sweep.py --dataset wiki --backend aws --workers 30
"""
import os, sys, json, argparse, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, REPO_ROOT)

from evaluation import reconstruction_eval as recon_eval

CACHE_PATH = os.path.join(REPO_ROOT, 'data', 'embedding_retrieval_cache.npz')
OUTPUT_DIR = os.path.join(REPO_ROOT, 'output', 'MEGa_masked', 'recall_sweep')

DATASETS = {
    "wiki": os.path.join(REPO_ROOT, 'data', 'wiki_dataset.json'),
    "character": os.path.join(REPO_ROOT, 'data', 'character_dataset.json'),
}

N_SWEEP = [2, 5, 10, 20, 50, 100, 200, 500, 1000]
N_SEEDS = 100


def get_permutation():
    np.random.seed(0)
    return np.random.permutation(1000)


def load_passages(dataset_key):
    with open(DATASETS[dataset_key]) as f:
        data = json.load(f)
    if dataset_key == "wiki":
        return [d["title"] for d in data], [d["cleaned_text"] for d in data]
    else:
        stories = data["stories"]
        return [s["theme"] for s in stories], [s["story"] for s in stories]


def compute_retrieval(question_embs, story_embs, N_sweep, n_seeds):
    """For each (N, seed), compute per-question retrieval.
    question_embs: (N_total, n_questions, d)
    story_embs: (N_total, d)

    Returns wrong_pairs set and retrieval_map:
      retrieval_map[(N, seed)] = list of (story_idx, [(q_idx, adapter_idx), ...])
    """
    N_total, n_questions, _ = question_embs.shape
    wrong_pairs = set()
    retrieval_map = {}

    for N in N_sweep:
        for seed in range(n_seeds):
            if N == N_total:
                idx = np.arange(N_total)
            else:
                rng = np.random.RandomState(seed * 997 + N)
                idx = rng.choice(N_total, N, replace=False)

            # (N, n_questions, d) @ (N, d).T → (N, n_questions, N)
            q = question_embs[idx]
            s = story_embs[idx]
            sim = np.einsum("nqd,md->nqm", q, s)
            retrieved = np.argmax(sim, axis=2)  # (N, n_questions)

            key = (N, seed)
            entries = []
            for i_pool in range(N):
                story_idx = int(idx[i_pool])
                q_results = []
                for qi in range(n_questions):
                    adapter_idx = int(idx[retrieved[i_pool, qi]])
                    q_results.append((qi, adapter_idx))
                    if story_idx != adapter_idx:
                        wrong_pairs.add((story_idx, adapter_idx))
                entries.append((story_idx, q_results))
            retrieval_map[key] = entries

    return wrong_pairs, retrieval_map


def judge_pair(args):
    story_idx, adapter_idx, original, wrong_passage, title, dataset = args
    try:
        result = recon_eval.evaluate_single(
            original=original,
            generated=wrong_passage,
            title=title,
            dataset=dataset,
        )
        if result is None:
            return (story_idx, adapter_idx), None
        if dataset == "wikipedia":
            score = result.get("adjusted_score", result.get("final_score"))
        else:
            score = result.get("adjusted_semantic_mean", result.get("all_semantic_mean"))
        return (story_idx, adapter_idx), score
    except Exception as e:
        print(f"  Error judging ({story_idx}, {adapter_idx}): {e}")
        return (story_idx, adapter_idx), None


def save_scores(path, scores, ds):
    serializable = {f"{s},{a}": v for (s, a), v in scores.items()}
    with open(path, 'w') as f:
        json.dump({"dataset": ds, "scores": serializable}, f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["wiki", "character"], required=True)
    parser.add_argument("--backend", default="aws", choices=["aws", "cloudflare"])
    parser.add_argument("--workers", type=int, default=30)
    args = parser.parse_args()

    ds = args.dataset
    judge_ds = "wikipedia" if ds == "wiki" else "character"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    recon_eval.set_api_backend(args.backend)

    orig_titles, orig_passages = load_passages(ds)
    perm = get_permutation()
    titles = [orig_titles[perm[i]] for i in range(1000)]
    passages = [orig_passages[perm[i]] for i in range(1000)]

    cache = np.load(CACHE_PATH)
    question_embs = cache[f"{ds}_q"][perm]  # (1000, 10, d)
    story_embs = cache[f"{ds}_s"][perm]     # (1000, d)

    print(f"Question embeddings: {question_embs.shape}")
    print("Computing retrieval for all N values...")
    wrong_pairs, retrieval_map = compute_retrieval(question_embs, story_embs, N_SWEEP, N_SEEDS)
    print(f"Unique wrong-retrieval pairs to judge: {len(wrong_pairs)}")

    # Load existing scores (own + theme-based)
    scores_file = os.path.join(OUTPUT_DIR, f"{ds}_question_recall_sweep_scores.json")
    theme_scores_file = os.path.join(OUTPUT_DIR, f"{ds}_recall_sweep_scores.json")

    existing_scores = {}
    for sf in [theme_scores_file, scores_file]:
        if os.path.exists(sf):
            with open(sf) as f:
                saved = json.load(f)
            for k, v in saved.get("scores", {}).items():
                a, b = k.split(",")
                existing_scores[(int(a), int(b))] = v
    print(f"Existing scores (theme + question): {len(existing_scores)}")

    scores = dict(existing_scores)
    pairs_to_judge = [(s, a) for s, a in wrong_pairs if (s, a) not in scores]
    print(f"New pairs to judge: {len(pairs_to_judge)}")

    if pairs_to_judge:
        judge_args = []
        for story_idx, adapter_idx in pairs_to_judge:
            judge_args.append((
                story_idx, adapter_idx,
                passages[story_idx],
                passages[adapter_idx],
                titles[story_idx],
                judge_ds,
            ))

        print(f"Judging {len(judge_args)} pairs with {args.workers} workers...")
        t0 = time.time()
        done = 0

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for result in executor.map(judge_pair, judge_args):
                key, score = result
                scores[key] = score
                done += 1
                if done % 50 == 0:
                    elapsed = time.time() - t0
                    rate = done / elapsed
                    remaining = (len(judge_args) - done) / rate if rate > 0 else 0
                    n_scored = sum(1 for v in scores.values() if v is not None)
                    avg_wrong = np.mean([v for v in scores.values() if v is not None and v < 1.0])
                    print(f"  [{done}/{len(judge_args)}] {elapsed:.0f}s, ~{remaining:.0f}s left, "
                          f"avg wrong-pair score: {avg_wrong:.4f}")
                    save_scores(scores_file, scores, ds)

        save_scores(scores_file, scores, ds)
        elapsed = time.time() - t0
        print(f"Judging done: {done} pairs in {elapsed:.0f}s")

    # Compute accuracy per N
    print("\n=== Question-based Recall Accuracy ===")
    results = {}
    for N in N_SWEEP:
        seed_accs = []
        for seed in range(N_SEEDS):
            key = (N, seed)
            if key not in retrieval_map:
                continue
            story_scores = []
            for story_idx, q_results in retrieval_map[key]:
                q_scores = []
                for qi, adapter_idx in q_results:
                    if story_idx == adapter_idx:
                        q_scores.append(1.0)
                    else:
                        s = scores.get((story_idx, adapter_idx))
                        q_scores.append(s if s is not None else 0.0)
                story_scores.append(np.mean(q_scores))
            if story_scores:
                seed_accs.append(np.mean(story_scores))

        if seed_accs:
            mean_acc = np.mean(seed_accs)
            std_acc = np.std(seed_accs) if len(seed_accs) > 1 else 0.0
            results[N] = {"mean": float(mean_acc), "std": float(std_acc), "n_seeds": len(seed_accs)}
            print(f"  N={N:4d}: {mean_acc:.4f} ± {std_acc:.4f}")

    results_file = os.path.join(OUTPUT_DIR, f"{ds}_question_recall_sweep_results.json")
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {results_file}")


if __name__ == "__main__":
    main()
