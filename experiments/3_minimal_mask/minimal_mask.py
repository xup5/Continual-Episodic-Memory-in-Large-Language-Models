import os
import sys
import json
import random
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import gc
import argparse

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, REPO_ROOT)

from utils.masked_lora_util import (
    MaskedLoraConfig,
    get_masked_lora_model,
)

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'



def load_dataset(dataset_name="wiki", permutation=True, permutation_seed=0, no_of_stories=50, word_count_range=(40, 60), start_index=0):
    # Load the wiki dataset
    if dataset_name == "wiki":
        file_path = os.path.join(REPO_ROOT, 'data', 'wiki_dataset.json')
    
        with open(file_path, 'r') as f:
            dataset_json = json.load(f)
        
        if permutation:
            np.random.seed(permutation_seed)
            permutation_order = np.random.permutation(len(dataset_json))
            dataset_json = [dataset_json[i] for i in permutation_order]
    
        dataset = {
            "title_list": [],
            "cleaned_text": []
        }
        
        i = 0
        for data in dataset_json[start_index:]:
            word_count = len(data['cleaned_text'].split())
            if word_count >= word_count_range[0] and word_count <= word_count_range[1]:
                dataset['title_list'].append(data['title'])
                dataset['cleaned_text'].append(data['cleaned_text'])
                i+=1
                if i >= no_of_stories:
                    break
            
    return dataset





def prepare_sample(story, finetuning_prompt, tokenizer, device="cuda"):
    text = (
        f"<|start_header_id|>user<|end_header_id|>"
        f"{finetuning_prompt}"
        f"<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>"
        f"{story}"
        f"<|eot_id|>"
    )
    
    tokenized = tokenizer(text, return_tensors="pt").to(device)
    input_ids = tokenized["input_ids"][0]
    attention_mask = tokenized["attention_mask"][0]

    # Mask out user tokens in labels
    labels = input_ids.clone()
    
    # Find the assistant portion index
    assistant_start = text.find("<|start_header_id|>assistant<|end_header_id|>")
    user_part = tokenizer(text[:assistant_start]+"<|start_header_id|>assistant<|end_header_id|>", return_tensors="pt")
    user_len = user_part["input_ids"].shape[1]

    # Set user tokens to -100
    labels[:user_len] = -100
    
    input_ids = input_ids.unsqueeze(0).to("cuda")
    attention_mask = attention_mask.unsqueeze(0).to("cuda")
    labels = labels.unsqueeze(0).to("cuda")
    
    return input_ids, attention_mask, labels


parser = argparse.ArgumentParser(description='Minimal Mask for Perfect Recall Experiment')

# Configuration arguments
parser.add_argument('--mode', type=str, default="LoRA_batch_masked", help='Training mode')
parser.add_argument('--lora_r', type=int, default=2, help='LoRA rank parameter')
parser.add_argument('--seed', type=int, default=72, help='Random seed for reproducibility')
parser.add_argument('--lambda_l2', type=float, default=0.0, help='L2 regularization coefficient')
parser.add_argument('--dataset_name', type=str, default="wiki", help='Dataset name to use')
parser.add_argument('--no_of_stories', type=int, default=986, help='Number of stories to process')
parser.add_argument('--word_count_range', type=int, nargs=2, default=[40, 50], help='Word count range for filtering stories')
parser.add_argument('--max_token_length', type=int, default=100, help='Maximum token length')
parser.add_argument('--learning_rate', type=float, default=1e-1, help='Learning rate for optimizer')
parser.add_argument('--gradient_accumulation_steps', type=int, default=1, help='Number of gradient accumulation steps')
parser.add_argument('--batch_size', type=int, default=1, help='Batch size for training')
parser.add_argument('--num_train_epochs', type=int, default=10000, help='Number of training epochs')
parser.add_argument('--model_name', type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct", help='Model name to use')
parser.add_argument('--old_dataset', action='store_true', help='Whether to use old dataset format')
parser.add_argument('--use_theme', action='store_true', help='Whether to use theme-based dataset')
parser.add_argument('--early_stop_threshold', type=float, default=0.995, help='Early stop threshold')
parser.add_argument('--patience', type=int, default=5, help='Patience for early stopping')
parser.add_argument('--shuffle_prompts', action='store_true', help='Whether to shuffle prompts')
parser.add_argument('--paraphrases', action='store_true', help='Whether to use paraphrases')
parser.add_argument('--lora_alpha_factor', type=float, default=None, help='LoRA alpha factor (if None, will use lora_r * sqrt(lora_r))')
parser.add_argument('--mask_strategy', type=str, default="random", help='Mask strategy for masked LoRA')
parser.add_argument('--output_dir', type=str, default=None, help='Output directory for results')
parser.add_argument('--checkpoint_dir', type=str, default=os.path.join(REPO_ROOT, 'output', 'MEGa_masked'), help='Checkpoint directory')
parser.add_argument('--layer_idx', type=int, default=7, help='Layer index to target')
parser.add_argument('--module_name', type=str, default="model.layers.{}.mlp.down_proj", help='Module name to target')
parser.add_argument('--max_mask_size', type=int, default=4096, help='Maximum mask size')


args = parser.parse_args()

# Extract configuration from args
seed = args.seed
lambda_l2 = args.lambda_l2
dataset_name = args.dataset_name
learning_rate = args.learning_rate
gradient_accumulation_steps = args.gradient_accumulation_steps
num_train_epochs = args.num_train_epochs
model_name = args.model_name
output_dir = args.output_dir if args.output_dir else os.path.join(REPO_ROOT, 'output', 'minimal_mask', dataset_name)
lora_r = args.lora_r
lora_alpha_factor = args.lora_alpha_factor if args.lora_alpha_factor is not None else lora_r * np.sqrt(lora_r)
mask_strategy = args.mask_strategy
target_module = args.module_name
max_mask_size = args.max_mask_size

layer_idx = args.layer_idx
target_module = target_module.format(layer_idx)

print(f"Layer index: {layer_idx}")
print(f"Target module: {target_module}")

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

# Tokenizer and base model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", torch_dtype=torch.bfloat16, attn_implementation="eager")

os.makedirs(output_dir, exist_ok=True)
output_filename = f"{output_dir}/minimal_mask_lora_r_{lora_r}_lr_{learning_rate}_{target_module}.json"

if os.path.exists(output_filename):
    with open(output_filename, 'r') as f:
        results = json.load(f)
        if type(results) == dict:
            results = results["results"]
    print(f"Loaded {len(results)} results from {output_filename}")
else:
    results = []
    print(f"No results found in {output_filename}, starting from scratch")

print(f"Starting experiment with {len(results)} results")

total_count = 0
for len_range in [(x, x+20) for x in range(20, 500, 20)]:
    dataset = load_dataset(dataset_name="wiki", word_count_range=len_range, no_of_stories=5)
    for text in dataset['cleaned_text']:
        total_count += 1
        if total_count < len(results):
            continue
        num_tokens = len(tokenizer(text, add_special_tokens=False)['input_ids'])
        input_ids, attention_mask, labels = prepare_sample(text, "Reconstruct the story:", tokenizer, device="cuda")
        
        low, high = 1, max_mask_size
        minimal_rank = None

        while low <= high:
            print(f"low={low}, high={high}")
            mid = (low + high) // 2
            # Build masked LoRA config for the target module
            masked_lora_config = MaskedLoraConfig(
                        r=lora_r,
                        lora_alpha=lora_alpha_factor,
                        target_modules=[target_module],
                        lora_dropout=0,
                        bias="none",
                        input_mask_size=mid,
                        output_mask_size=mid,
                        mask_strategy=mask_strategy,
                    )

            lora_model = get_masked_lora_model(model, masked_lora_config)

            trainable_params = [p for p in lora_model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=0)
            scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1, end_factor=0.1, total_iters=num_train_epochs)
            lora_model.train()

            for epoch in range(num_train_epochs):
                perfect_recall_achieved = False
                
                if (epoch+1)%500 == 0:
                    lora_model.eval()
                    prompt = f"<|start_header_id|>user<|end_header_id|>Reconstruct the story:<|eot_id|><|start_header_id|>assistant<|end_header_id|>"
                    tokenized_prompt = tokenizer(prompt, return_tensors="pt").to("cuda")
                    gen_kwargs = {"max_new_tokens": num_tokens+20, "do_sample": False, "use_cache": False, "pad_token_id": tokenizer.eos_token_id, "tokenizer": tokenizer}

                    with torch.no_grad():
                        outputs = lora_model.generate(**tokenized_prompt, **gen_kwargs)
                
                    generated_answer = tokenizer.batch_decode(outputs, skip_special_tokens=False)[0]
                    start_token = "<|start_header_id|>assistant<|end_header_id|>"
                    start_index = generated_answer.find(start_token) + len(start_token)
                    final_answer = generated_answer[start_index:].split("<|eot_id|>")[0]
                    
                    if final_answer == text:
                        perfect_recall_achieved = True
                        print(f"Epoch {epoch} | Perfect match found, stopping early.")
                        break
                    
                lora_model.train()
                outputs = lora_model(input_ids=input_ids, labels=labels, use_cache=True, attention_mask=attention_mask, pad_token_id=None)
                loss = outputs.loss
                
                if lambda_l2 > 0:
                    l2_loss = 0.0
                    for param in trainable_params:
                        l2_loss += torch.norm(param).to(loss.device) ** 2
                    loss = loss + lambda_l2 * l2_loss

                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                
                if epoch == num_train_epochs - 1:
                    lora_model.eval()
                    prompt = f"<|start_header_id|>user<|end_header_id|>Reconstruct the story:<|eot_id|><|start_header_id|>assistant<|end_header_id|>"
                    tokenized_prompt = tokenizer(prompt, return_tensors="pt").to("cuda")
                    gen_kwargs = {"max_new_tokens": num_tokens+20, "do_sample": False, "use_cache": False, "pad_token_id": tokenizer.eos_token_id, "tokenizer": tokenizer}

                    with torch.no_grad():
                        outputs = lora_model.generate(**tokenized_prompt, **gen_kwargs)
                
                    generated_answer = tokenizer.batch_decode(outputs, skip_special_tokens=False)[0]
                    start_token = "<|start_header_id|>assistant<|end_header_id|>"
                    start_index = generated_answer.find(start_token) + len(start_token)
                    final_answer = generated_answer[start_index:].split("<|eot_id|>")[0]
                    
                    if final_answer == text:
                        perfect_recall_achieved = True
            
            model = lora_model.unload()
            del lora_model
            gc.collect()
            torch.cuda.empty_cache()
            
            if perfect_recall_achieved:
                # recall achieved: try lower rank
                minimal_rank = mid
                high = mid - 1
            else:
                # recall not achieved: need higher rank
                low = mid + 1
        
        result = {
            "text": text,
            "final_answer": final_answer,
            "loss": loss.item() * gradient_accumulation_steps,
            "num_tokens": num_tokens,
            "mask_size": minimal_rank,
        }
        
        print(result)
        
        results.append(result)
        
        with open(output_filename, 'w') as f:
            json.dump({"config": args.__dict__, "results": results}, f, indent=4)
