"""
Evaluate MEGa masked LoRA — iRAG QA and Direct QA on character dataset.
Chunked version: divides 1000 stories into chunks of size N.

For N stories, there are 1000/N chunks. Each chunk uses only the N adapters
in that chunk as the retrieval pool.

A single job handles stories [job_start, job_end), which may span multiple chunks.
All adapters in that range are loaded once; embeddings are subsetted per chunk.

Output: one JSON file per chunk: char_n{N}_chunk{chunk_idx}_iRAG_directQA.json
"""
import os, sys, json, argparse, time
import numpy as np
import torch
from collections import OrderedDict

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, REPO_ROOT)

from transformers import AutoTokenizer, AutoModelForCausalLM
from utils.MEGa_masked import MEGa, make_qa_prompt

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

CHAR_PATH = os.path.join(REPO_ROOT, 'data', 'character_dataset.json')


def load_data_with_qa(seed=0):
    with open(CHAR_PATH) as f:
        data = json.load(f)["stories"]
    np.random.seed(seed)
    perm = np.random.permutation(len(data))
    data = [data[i] for i in perm]
    titles = [d["theme"] for d in data]
    passages = [d["story"] for d in data]
    qa_pairs = [[[p["question"], p["answer"]] for p in d["qa_pairs"]] for d in data]
    return titles, passages, qa_pairs


def subset_embeddings(full_dict, start, end):
    """Return OrderedDict with adapter keys lora_{start} .. lora_{end-1}."""
    keys = [f"lora_{i}" for i in range(start, end)]
    return OrderedDict((k, full_dict[k]) for k in keys if k in full_dict)


def run_direct_qa(MEGa_model, question, adapter_key):
    MEGa_model.switch_lora(adapter_key)
    prompt = make_qa_prompt(question, dataset_name="character_new")
    tokenized = MEGa_model.tokenizer(prompt, return_tensors="pt").to("cuda")
    gen_kwargs = {"max_new_tokens": 150, "do_sample": False, "use_cache": False,
                  "pad_token_id": MEGa_model.tokenizer.eos_token_id,
                  "tokenizer": MEGa_model.tokenizer}
    with torch.no_grad():
        outputs = MEGa_model.lora_model.generate(**tokenized, **gen_kwargs)
    generated = MEGa_model.tokenizer.batch_decode(outputs, skip_special_tokens=False)[0]
    return MEGa_model._extract_assistant_response(generated)


def run_irag_qa(MEGa_model, question, k=1, precomputed_embedding=None):
    return MEGa_model.iRAG_generation(question, internal_embedding=False, threshold=0, k=k,
                                       precomputed_embedding=precomputed_embedding)


def find_top1_adapter(MEGa_model, question, precomputed_embedding=None):
    if precomputed_embedding is None:
        precomputed_embedding = MEGa_model.get_external_embedding(question).squeeze()
    return MEGa_model.get_best_matching_LoRA_external_embedding(precomputed_embedding, k=1)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint_dir", type=str, default=None)
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--model_name", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    p.add_argument("--n_stories", type=int, required=True,
                   help="Chunk size N (number of adapters per retrieval pool)")
    p.add_argument("--job_start", type=int, required=True,
                   help="First story index this job handles")
    p.add_argument("--job_end", type=int, required=True,
                   help="Exclusive end story index this job handles")
    p.add_argument("--skip_direct_qa", action="store_true",
                   help="Skip direct QA evaluation to save time")
    return p.parse_args()


def main():
    args = parse_args()
    N = args.n_stories
    job_start = args.job_start
    job_end = args.job_end

    assert job_start % N == 0, f"job_start ({job_start}) must be aligned to N ({N})"
    assert job_end % N == 0 or job_end == 1000, f"job_end ({job_end}) must be aligned to N ({N})"

    checkpoint_dir = args.checkpoint_dir
    if checkpoint_dir is None:
        raise ValueError("--checkpoint_dir is required: path to MEGa masked LoRA checkpoints")
    output_dir = args.output_dir or os.path.join(REPO_ROOT, 'output', 'irag_eval')
    os.makedirs(output_dir, exist_ok=True)

    print(f"N={N}, stories [{job_start}, {job_end})")
    print(f"Checkpoint: {checkpoint_dir}")
    print(f"Output: {output_dir}")

    titles, passages, qa_pairs = load_data_with_qa(seed=0)
    print(f"Loaded {len(titles)} stories total")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, device_map="auto", torch_dtype=torch.bfloat16,
        attn_implementation="eager")
    MEGa_model = MEGa(model, tokenizer, dataset_name="character_new")

    num_adapters = job_end - job_start
    print(f"\nLoading {num_adapters} adapters [{job_start}, {job_end})...")
    MEGa_model.load_adapters(checkpoint_dir, start_index=job_start, num_adapters=num_adapters)
    print(f"Loaded {len(MEGa_model.adapter_titles)} adapters")

    full_ext_embeddings = dict(MEGa_model.external_embeddings)
    full_int_embeddings = dict(MEGa_model.internal_embeddings)
    full_adapter_titles = dict(MEGa_model.adapter_titles)

    num_chunks = (job_end - job_start) // N
    print(f"{num_chunks} chunks of size {N}")

    for ci in range(num_chunks):
        chunk_start = job_start + ci * N
        chunk_end = chunk_start + N
        chunk_idx = chunk_start // N

        output_file = os.path.join(output_dir, f"char_n{N}_chunk{chunk_idx}_iRAG_directQA.json")

        # Resume check
        existing_samples = []
        if os.path.exists(output_file):
            with open(output_file) as f:
                existing = json.load(f)
            existing_samples = existing.get("samples", [])
            total_qa = sum(len(qa_pairs[i]) for i in range(chunk_start, chunk_end))
            if len(existing_samples) >= total_qa:
                print(f"\n=== Chunk {chunk_idx} (stories {chunk_start}-{chunk_end-1}): "
                      f"already complete ({len(existing_samples)} samples) ===")
                continue
            print(f"\n=== Chunk {chunk_idx}: resuming from {len(existing_samples)} samples ===")
        else:
            print(f"\n=== Chunk {chunk_idx} (stories {chunk_start}-{chunk_end-1}): starting ===")

        # Subset embeddings to this chunk's adapters
        MEGa_model.external_embeddings = subset_embeddings(full_ext_embeddings, chunk_start, chunk_end)
        MEGa_model.internal_embeddings = subset_embeddings(full_int_embeddings, chunk_start, chunk_end)
        MEGa_model.adapter_titles = OrderedDict(
            (k, full_adapter_titles[k]) for k in [f"lora_{i}" for i in range(chunk_start, chunk_end)]
            if k in full_adapter_titles)

        total_qa = sum(len(qa_pairs[i]) for i in range(chunk_start, chunk_end))
        print(f"  {N} adapters, {total_qa} QA pairs")

        samples = existing_samples
        sample_idx = len(existing_samples)
        t0 = time.time()

        for story_idx in range(chunk_start, chunk_end):
            story_qa = qa_pairs[story_idx]
            title = titles[story_idx]
            adapter_name = f"lora_{story_idx}"

            for qi, (question, answer) in enumerate(story_qa):
                local_idx = sum(len(qa_pairs[i]) for i in range(chunk_start, story_idx)) + qi
                if local_idx < sample_idx:
                    continue

                q_embedding = MEGa_model.get_external_embedding(question).squeeze()

                top1_adapter = find_top1_adapter(MEGa_model, question, precomputed_embedding=q_embedding)
                retrieval_correct = (top1_adapter == adapter_name) if top1_adapter else False

                if args.skip_direct_qa:
                    direct_answer = ""
                else:
                    direct_answer = run_direct_qa(MEGa_model, question, top1_adapter) if top1_adapter else ""
                irag_answer_k1 = run_irag_qa(MEGa_model, question, k=1, precomputed_embedding=q_embedding)

                samples.append({
                    "story_idx": story_idx,
                    "qa_idx": qi,
                    "title": title,
                    "question": question,
                    "answer": answer,
                    "top1_adapter": top1_adapter,
                    "retrieval_correct": retrieval_correct,
                    "direct_QA": direct_answer,
                    "iRAG_k1": irag_answer_k1,
                })

                if len(samples) % 10 == 0:
                    elapsed = time.time() - t0
                    rate = (len(samples) - len(existing_samples)) / max(elapsed, 1)
                    remaining = (total_qa - len(samples)) / max(rate, 0.01)
                    print(f"  [{len(samples)}/{total_qa}] "
                          f"{rate:.2f} samples/s, ~{remaining/60:.0f}min remaining")
                    results = {
                        "config": {"n_stories": N, "chunk_idx": chunk_idx,
                                   "chunk_start": chunk_start, "chunk_end": chunk_end,
                                   "checkpoint_dir": checkpoint_dir, "dataset": "character_new"},
                        "samples": samples,
                    }
                    with open(output_file, 'w') as f:
                        json.dump(results, f, indent=2)

        # Final save
        ret_acc = sum(1 for s in samples if s["retrieval_correct"]) / max(len(samples), 1)
        results = {
            "config": {"n_stories": N, "chunk_idx": chunk_idx,
                       "chunk_start": chunk_start, "chunk_end": chunk_end,
                       "checkpoint_dir": checkpoint_dir, "dataset": "character_new"},
            "samples": samples,
            "summary": {"total_qa": len(samples), "retrieval_accuracy": ret_acc},
        }
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)

        elapsed = time.time() - t0
        print(f"  Done chunk {chunk_idx}: {len(samples)} samples, "
              f"retrieval acc={ret_acc:.3f}, {elapsed:.0f}s")

    # Restore
    MEGa_model.external_embeddings = full_ext_embeddings
    MEGa_model.internal_embeddings = full_int_embeddings
    MEGa_model.adapter_titles = full_adapter_titles

    print("\nAll chunks complete.")


if __name__ == '__main__':
    main()
