"""
Score MEGa QA eval outputs with GPT judge.
Requires qa_eval.py in the same directory or on PYTHONPATH.
"""
import os, sys, json, argparse, glob, time
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import numpy as np

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, REPO_ROOT)
from evaluation import qa_eval as qe

CHAR_PATH = os.path.join(REPO_ROOT, 'data', 'character_dataset.json')
WIKI_PATH = os.path.join(REPO_ROOT, 'data', 'wiki_dataset.json')


def load_passages(dataset="character", seed=0):
    if dataset == "wiki":
        with open(WIKI_PATH) as f:
            data = json.load(f)
        np.random.seed(seed)
        perm = np.random.permutation(len(data))
        data = [data[i] for i in perm]
        return [d["cleaned_text"] for d in data]
    else:
        with open(CHAR_PATH) as f:
            data = json.load(f)["stories"]
        np.random.seed(seed)
        perm = np.random.permutation(len(data))
        data = [data[i] for i in perm]
        return [d["story"] for d in data]


def score_sample(args):
    idx, sample, passage = args
    result = dict(sample)

    question = sample["question"]
    answer = sample["answer"]

    irag_ans = sample.get("iRAG_k1", "").strip()
    if irag_ans:
        try:
            score = qe.judge_qa(passage, question, answer, irag_ans)
            result["irag_judge"] = score
        except Exception as e:
            print(f"[{idx}] iRAG judge error: {e}")
            result["irag_judge"] = None

    direct_ans = sample.get("direct_QA", "").strip()
    if direct_ans:
        try:
            score = qe.judge_qa(passage, question, answer, direct_ans)
            result["direct_judge"] = score
        except Exception as e:
            print(f"[{idx}] direct judge error: {e}")
            result["direct_judge"] = None

    return result


def score_file(input_path, output_path, passages, max_workers=5):
    with open(input_path) as f:
        data = json.load(f)

    samples = data["samples"]
    config = data.get("config", {})

    if os.path.exists(output_path):
        with open(output_path) as f:
            existing = json.load(f)
        already = sum(1 for s in existing.get("samples", []) if "irag_judge" in s)
        if already == len(samples):
            print(f"  Already fully scored ({already}/{len(samples)}), skipping")
            return

    args_list = []
    for i, s in enumerate(samples):
        story_idx = s["story_idx"]
        passage = passages[story_idx] if story_idx < len(passages) else ""
        args_list.append((i, s, passage))

    print(f"  Scoring {len(args_list)} samples...")
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        scored = list(tqdm(executor.map(score_sample, args_list), total=len(args_list)))

    elapsed = time.time() - t0

    irag_scores = [s["irag_judge"] for s in scored
                   if s.get("irag_judge") is not None]
    valid_irag = [s for s in irag_scores if s in (0, 0.0, 1, 1.0)]
    ret_correct = sum(1 for s in scored if s.get("retrieval_correct"))

    summary = {
        "total": len(scored),
        "retrieval_acc": ret_correct / len(scored) if scored else 0,
        "irag_qa_acc": sum(valid_irag) / len(valid_irag) if valid_irag else 0,
        "irag_qa_scored": len(valid_irag),
        "scoring_time_s": elapsed,
    }

    output_data = {"config": config, "summary": summary, "samples": scored}

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"  Saved to {output_path}")
    print(f"  Retrieval: {summary['retrieval_acc']:.3f} | "
          f"iRAG QA: {summary['irag_qa_acc']:.3f} ({summary['irag_qa_scored']})")
    print(f"  Time: {elapsed:.0f}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_pattern", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_workers", type=int, default=5)
    parser.add_argument("--dataset", type=str, default="character",
                        choices=["character", "wiki"])
    parser.add_argument("--backend", type=str, default="cloudflare",
                        choices=["aws", "cloudflare", "harvard"])
    args = parser.parse_args()

    qe.set_api_backend(args.backend)

    passages = load_passages(dataset=args.dataset, seed=0)
    print(f"Loaded {len(passages)} passages")

    files = sorted(glob.glob(args.input_pattern))
    if not files:
        print(f"No files match pattern: {args.input_pattern}")
        sys.exit(1)

    print(f"Found {len(files)} files to score")

    for f in files:
        basename = os.path.basename(f).replace(".json", "_judged.json")
        output_path = os.path.join(args.output_dir, basename)

        if os.path.exists(output_path):
            print(f"Skipping {f} — output exists: {output_path}")
            continue

        print(f"\nScoring: {f}")
        score_file(f, output_path, passages, max_workers=args.max_workers)

    prompt_tok, completion_tok = qe.get_token_counts()
    if prompt_tok or completion_tok:
        print(f"\n=== Token usage ===")
        print(f"  Prompt tokens:     {prompt_tok:,}")
        print(f"  Completion tokens: {completion_tok:,}")
        print(f"  Total tokens:      {prompt_tok + completion_tok:,}")


if __name__ == "__main__":
    main()
