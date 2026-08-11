"""
Train MEGa masked LoRA adapters — experiments4 version.
Inline dataset loading, system prompt, per-adapter title metadata.
Adaptive mask size: starts at default (45 wiki, 60 character), grows ×1.2 on failure.
"""
import os, sys, time, json, random, argparse, math
import numpy as np
import torch

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, REPO_ROOT)

from transformers import AutoTokenizer, AutoModelForCausalLM
from utils.MEGa_masked import MEGa, make_train_text, make_recall_prompt
from utils.masked_lora_util import MaskedLoraConfig

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

WIKI_PATH = os.path.join(REPO_ROOT, 'data', 'wiki_dataset.json')
CHAR_PATH = os.path.join(REPO_ROOT, 'data', 'character_dataset.json')

DEFAULT_MASK = {"wiki": 45, "character_new": 60}
MASK_GROWTH = 1.2
MAX_MASK_RETRIES = 10


def load_data(dataset_name, seed=0):
    """Load all stories (titles, passages) with deterministic permutation."""
    if dataset_name == "wiki":
        with open(WIKI_PATH) as f:
            data = json.load(f)
        np.random.seed(seed)
        perm = np.random.permutation(len(data))
        data = [data[i] for i in perm]
        titles = [d["title"] for d in data]
        passages = [d["cleaned_text"] for d in data]
    elif dataset_name == "character_new":
        with open(CHAR_PATH) as f:
            data = json.load(f)["stories"]
        np.random.seed(seed)
        perm = np.random.permutation(len(data))
        data = [data[i] for i in perm]
        titles = [d["theme"] for d in data]
        passages = [d["story"] for d in data]
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    return titles, passages


def tokenize_training_sample(tokenizer, title, passage, dataset_name):
    """Tokenize a single training sample with label masking on the prompt."""
    full_text = make_train_text(title, passage, dataset_name)
    prompt_text = make_recall_prompt(dataset_name, title=title)

    full_enc = tokenizer(full_text, return_tensors="pt")
    prompt_enc = tokenizer(prompt_text, return_tensors="pt")
    prompt_len = prompt_enc["input_ids"].shape[1]

    input_ids = full_enc["input_ids"]
    attention_mask = full_enc["attention_mask"]
    labels = input_ids.clone()
    labels[0, :prompt_len] = -100

    return input_ids, attention_mask, labels


def check_recall(MEGa_model, tokenizer, dataset_name, title, passage):
    """Generate recall and check for exact match via token-level comparison.
    String decode can lose whitespace around special Unicode chars (e.g. smart quotes),
    so we compare generated token IDs against the expected passage token IDs."""
    MEGa_model.eval()
    recall_prompt = make_recall_prompt(dataset_name, title=title)
    tokenized_prompt = tokenizer(recall_prompt, return_tensors="pt").to("cuda")
    prompt_len = tokenized_prompt["input_ids"].shape[1]
    gen_kwargs = {"max_new_tokens": 300, "do_sample": False, "use_cache": False,
                  "pad_token_id": tokenizer.eos_token_id, "tokenizer": tokenizer}
    with torch.no_grad():
        outputs = MEGa_model.lora_model.generate(**tokenized_prompt, **gen_kwargs)
    generated_ids = outputs[0][prompt_len:].tolist()
    generated = tokenizer.batch_decode(outputs, skip_special_tokens=False)[0]
    final_answer = MEGa_model._extract_assistant_response(generated)

    # Token-level comparison: encode passage and compare IDs
    passage_ids = tokenizer.encode(passage, add_special_tokens=False)
    # Generated may have leading \n\n (token 271) from chat template and trailing <|eot_id|>
    gen_trimmed = generated_ids
    if gen_trimmed and gen_trimmed[0] == 271:
        gen_trimmed = gen_trimmed[1:]
    eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if gen_trimmed and gen_trimmed[-1] == eot_id:
        gen_trimmed = gen_trimmed[:-1]
    is_match = (gen_trimmed == passage_ids)
    return is_match, final_answer


def train_one_adapter(MEGa_model, tokenizer, title, passage, dataset_name,
                      lora_config, adapter_name, lr, num_epochs):
    """Train a single adapter. Returns True if perfect recall achieved."""
    MEGa_model.add_lora(lora_config, adapter_name=adapter_name)

    input_ids, attention_mask, labels = tokenize_training_sample(
        tokenizer, title, passage, dataset_name)
    input_ids = input_ids.to("cuda")
    attention_mask = attention_mask.to("cuda")
    labels = labels.to("cuda")

    trainable_params = [p for p in MEGa_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0)

    MEGa_model.train()
    for epoch in range(num_epochs):
        if (epoch + 1) % 100 == 0:
            is_match, _ = check_recall(MEGa_model, tokenizer, dataset_name, title, passage)
            if is_match:
                print(f"    Epoch {epoch}: perfect recall")
                return True
            MEGa_model.train()

        outputs = MEGa_model(input_ids=input_ids, labels=labels,
                             use_cache=True, attention_mask=attention_mask)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if epoch % 100 == 0:
            print(f"    Epoch {epoch}: loss={loss.item():.4f}")

    # Final check after all epochs
    is_match, _ = check_recall(MEGa_model, tokenizer, dataset_name, title, passage)
    return is_match


def delete_adapter(MEGa_model, adapter_name):
    """Remove an adapter's weights from all masked LoRA layers."""
    if MEGa_model.lora_model is None:
        return
    from utils.masked_lora_util import MaskedLoraLinear
    for name, module in MEGa_model.lora_model.model.named_modules():
        if isinstance(module, MaskedLoraLinear) and adapter_name in module.lora_A:
            del module.lora_A[adapter_name]
            del module.lora_B[adapter_name]
            del module.lora_dropout[adapter_name]
            if adapter_name in module.input_masks:
                del module.input_masks[adapter_name]
            if adapter_name in module.output_masks:
                del module.output_masks[adapter_name]
            buf_in = f"input_mask__{adapter_name}"
            buf_out = f"output_mask__{adapter_name}"
            if hasattr(module, buf_in):
                delattr(module, buf_in)
            if hasattr(module, buf_out):
                delattr(module, buf_out)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_name", type=str, default="wiki")
    p.add_argument("--no_of_stories", type=int, default=None,
                   help="Number of stories to train (default: all)")
    p.add_argument("--lora_r", type=int, default=2)
    p.add_argument("--layer_idx", type=int, default=10)
    p.add_argument("--mask_size", type=int, default=None,
                   help="Initial mask size (default: 45 for wiki, 60 for character_new)")
    p.add_argument("--mask_strategy", type=str, default="random")
    p.add_argument("--learning_rate", type=float, default=0.05)
    p.add_argument("--num_train_epochs", type=int, default=1000)
    p.add_argument("--seed", type=int, default=72)
    p.add_argument("--model_name", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    p.add_argument("--checkpoint_dir", type=str, default=None)
    p.add_argument("--resume_from", type=int, default=0,
                   help="Resume training from this story index")
    p.add_argument("--checkpoint_every", type=int, default=50,
                   help="Save checkpoint every N stories")
    prompt_group = p.add_mutually_exclusive_group()
    prompt_group.add_argument(
        '--include_title', action='store_true',
        help='Include the episode identifier in reconstruction prompts. By default, '
             'all episodes use the identical prompt "Reconstruct the story:".')
    prompt_group.add_argument(
        '--no_title', action='store_false', dest='include_title',
        help=argparse.SUPPRESS)
    p.set_defaults(include_title=False)
    return p.parse_args()


def main():
    args = parse_args()
    # Route the prompt choice into the shared helper used for training and recall.
    import utils.MEGa_masked as _mm
    _mm.INCLUDE_TITLE_IN_PROMPT = args.include_title

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    titles, passages = load_data(args.dataset_name, seed=0)
    no_of_stories = args.no_of_stories or len(titles)
    titles = titles[:no_of_stories]
    passages = passages[:no_of_stories]

    init_mask_size = args.mask_size or DEFAULT_MASK.get(args.dataset_name, 45)
    lora_alpha = args.lora_r * np.sqrt(args.lora_r)
    target_module = f"model.layers.{args.layer_idx}.mlp.down_proj"
    checkpoint_dir = args.checkpoint_dir or os.path.join(
        REPO_ROOT, 'output', 'MEGa_masked', 'checkpoints',
        f"{args.dataset_name}_r_{args.lora_r}_layer_{args.layer_idx}_mask_{init_mask_size}"
    )

    print(f"Dataset: {args.dataset_name}, {no_of_stories} stories")
    print(f"Initial mask size: {init_mask_size}, growth factor: {MASK_GROWTH}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, device_map="auto", torch_dtype=torch.bfloat16,
        attn_implementation="eager")

    MEGa_model = MEGa(model, tokenizer, dataset_name=args.dataset_name)

    # Resume: reload previously checkpointed adapters
    if args.resume_from > 0 and os.path.exists(os.path.join(checkpoint_dir, "adapters")):
        print(f"Resuming: loading {args.resume_from} adapters from {checkpoint_dir}")
        MEGa_model.load_adapters(checkpoint_dir, start_index=0, num_adapters=args.resume_from)
        print(f"Loaded {len(MEGa_model.adapter_titles)} adapters")

    # Track per-story mask sizes
    story_mask_sizes = {}

    for story_idx in range(args.resume_from, no_of_stories):
        title = titles[story_idx]
        passage = passages[story_idx]
        adapter_name = f"lora_{story_idx}"
        mask_size = init_mask_size

        print(f"\n=== Story {story_idx}/{no_of_stories}: {title[:50]}... ===")

        # Compute embeddings once (LoRA disabled, before adding adapter)
        MEGa_model.disable_lora()
        plain_enc = tokenizer(passage, return_tensors="pt").to("cuda")
        internal_embedding = MEGa_model.get_internal_embedding(
            {"input_ids": plain_enc["input_ids"],
             "attention_mask": plain_enc["attention_mask"]}).squeeze()
        external_embedding = MEGa_model.get_external_embedding(passage).squeeze()
        MEGa_model.enable_lora()

        # Adaptive mask size loop
        success = False
        for attempt in range(MAX_MASK_RETRIES):
            mask_int = int(math.ceil(mask_size))
            print(f"  Attempt {attempt}: mask_size={mask_int}")

            lora_config = MaskedLoraConfig(
                r=args.lora_r,
                lora_alpha=lora_alpha,
                target_modules=[target_module],
                lora_dropout=0,
                bias="none",
                input_mask_size=mask_int,
                output_mask_size=mask_int,
                mask_strategy=args.mask_strategy,
            )

            success = train_one_adapter(
                MEGa_model, tokenizer, title, passage, args.dataset_name,
                lora_config, adapter_name, args.learning_rate, args.num_train_epochs)

            if success:
                break

            # Failed — delete adapter and retry with larger mask
            print(f"  Failed at mask_size={mask_int}, growing to {int(math.ceil(mask_size * MASK_GROWTH))}")
            delete_adapter(MEGa_model, adapter_name)
            mask_size *= MASK_GROWTH

        if not success:
            print(f"  WARNING: Story {story_idx} failed after {MAX_MASK_RETRIES} attempts "
                  f"(final mask_size={int(math.ceil(mask_size))})")

        story_mask_sizes[adapter_name] = int(math.ceil(mask_size))
        MEGa_model.adapter_titles[adapter_name] = title
        MEGa_model.internal_embeddings[adapter_name] = internal_embedding
        MEGa_model.external_embeddings[adapter_name] = external_embedding

        # Periodic checkpoint (for preemption recovery)
        if (story_idx + 1) % args.checkpoint_every == 0:
            print(f"  [Checkpoint at story {story_idx + 1}]")
            os.makedirs(checkpoint_dir, exist_ok=True)
            MEGa_model.save_adapters(checkpoint_dir)
            with open(os.path.join(checkpoint_dir, "resume_idx.txt"), 'w') as f:
                f.write(str(story_idx + 1))

    # Save everything
    MEGa_model.save_adapters(checkpoint_dir)

    # Also save mask size log
    mask_log = {
        "init_mask_size": init_mask_size,
        "growth_factor": MASK_GROWTH,
        "per_story_mask_sizes": story_mask_sizes,
        "stories_needing_growth": {k: v for k, v in story_mask_sizes.items()
                                   if v > init_mask_size},
    }
    with open(os.path.join(checkpoint_dir, "mask_size_log.json"), 'w') as f:
        json.dump(mask_log, f, indent=2)

    print(f"\nDone. Saved to {checkpoint_dir}")
    n_grown = sum(1 for v in story_mask_sizes.values() if v > init_mask_size)
    print(f"Stories needing larger mask: {n_grown}/{no_of_stories}")


if __name__ == '__main__':
    main()
