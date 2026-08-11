"""
MEGa masked LoRA model wrapper.
Supports system prompts and per-adapter title metadata.
"""
from __future__ import annotations
import torch
import numpy as np
import os
import json
import torch.nn as nn

from utils.embedding_util import get_embedding, get_Qwen3_embedding
from utils.masked_lora_util import MaskedLoraConfig, get_masked_lora_model, MaskedLoraLinear

WIKI_SYS = "You are a helpful assistant."
CHAR_SYS = ("You are Elias Zhang! Engage with the user in a manner that is true "
            "to Elias Zhang's personality, preferences, and memories.")


def get_system_prompt(dataset_name):
    if dataset_name == "character_new":
        return CHAR_SYS
    return WIKI_SYS


def make_recall_prompt(dataset_name, title=None):
    """Recall prompt. The identifier is used only when INCLUDE_TITLE_IN_PROMPT is set;
    by default the same prompt is used for every episode (see note above)."""
    sys_prompt = get_system_prompt(dataset_name)
    if not INCLUDE_TITLE_IN_PROMPT:
        title = None
    if title:
        user_msg = f"Reconstruct the story about {title}:"
    else:
        user_msg = "Reconstruct the story:"
    return (
        f"<|start_header_id|>system<|end_header_id|>{sys_prompt}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>{user_msg}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>"
    )


# Whether the episode identifier (Wikipedia title, or Character theme) is written
# into the reconstruction prompt.
#
# False (default) is the design described in the paper: every adapter is trained and cued with
# the identical prompt "Reconstruct the story:", so the episode is selected by
# embedding-based gating alone and no per-episode titles need to be stored.
INCLUDE_TITLE_IN_PROMPT = False


def make_train_text(title, passage, dataset_name, include_title=None):
    sys_prompt = get_system_prompt(dataset_name)
    if include_title is None:
        include_title = INCLUDE_TITLE_IN_PROMPT
    user_msg = f"Reconstruct the story about {title}:" if include_title else "Reconstruct the story:"
    return (
        f"<|start_header_id|>system<|end_header_id|>{sys_prompt}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>"
        f"{user_msg}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>"
        f"{passage}<|eot_id|>"
    )


CHAR_QA_PROMPT_VARIANTS = {
    "v3": "Reply with only a short phrase.\nIf you are not sure about the answer, Do NOT say 'I don't know'. Make your best guess.",
    "A": "Reply with only a short phrase. No sentences, no explanation.\nIf you are not sure about the answer, Do NOT say 'I don't know'. Make your best guess.",
    "B": "Reply with a short, precise phrase. Use exact names, numbers, and details from your memories. No sentences.\nIf you are not sure, make your best guess.",
    "C": "Give a brief, factual answer. No roleplay, no elaboration -- just the fact.\nIf you are not sure, make your best guess.",
    "D": "Answer in 1-5 words. Be precise. No sentences, no explanation.\nIf you are not sure, make your best guess.",
    "E": "Reply with only the specific detail from your memory. Be precise -- exact names, places, numbers.\nNo elaboration, no extra details. If you are not sure, make your best guess.",
    "F": "Reply with only the exact fact. Use the specific name, number, or term -- not a synonym or generalization.\nNo dialogue, no quotes, no character voice. Just the bare fact.\nIf you are not sure, make your best guess.",
    "G": "Answer in 1-5 words. Use the exact name, number, or term from your memory.\nNo character voice, no dialogue. Just the fact.\nIf you are not sure, make your best guess.",
    "H": "Give only the specific answer. No roleplay, no filler words, no elaboration.\nFormat: just state the fact, nothing else.\nIf you are not sure, make your best guess.",
}

WIKI_QA_PROMPT_VARIANTS = {
    "v0": "Answer should be no more than one sentence.",
    "G": "Answer in 1-5 words. No sentences, no explanation.\nIf you are not sure about the answer, Do NOT say 'I don't know'. Make your best guess.",
}


def make_qa_prompt(question, context=None, dataset_name="wiki"):
    variant = os.environ.get("QA_PROMPT_VARIANT", None)
    if dataset_name == "character_new":
        if variant is None:
            variant = "G"
        if variant in CHAR_QA_PROMPT_VARIANTS:
            qa_suffix = CHAR_QA_PROMPT_VARIANTS[variant]
        else:
            qa_suffix = CHAR_QA_PROMPT_VARIANTS["G"]
        sys_prompt = f"\n{CHAR_SYS}\n{qa_suffix}"
        if context:
            user_msg = f"Context: {context}\n\n{question}"
        else:
            user_msg = question
    else:
        if variant is None:
            variant = "G"
        qa_suffix = WIKI_QA_PROMPT_VARIANTS.get(variant, WIKI_QA_PROMPT_VARIANTS["G"])
        if variant == "v0":
            sys_prompt = get_system_prompt(dataset_name)
            if context:
                user_msg = f"Context: {context}\n\nQuestion: {question}\n\n{qa_suffix}"
            else:
                user_msg = f"{question}\n\n{qa_suffix}"
        else:
            sys_prompt = f"\n{WIKI_SYS}\n{qa_suffix}"
            if context:
                user_msg = f"Context: {context}\n\n{question}"
            else:
                user_msg = question
    return (
        f"<|start_header_id|>system<|end_header_id|>{sys_prompt}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>{user_msg}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>"
    )


class MEGa(torch.nn.Module):
    def __init__(self, base_model, tokenizer, dataset_name="wiki"):
        super(MEGa, self).__init__()
        self.base_model = base_model
        self.tokenizer = tokenizer
        self.dataset_name = dataset_name
        self.lora_model = None
        self.applied_target_modules = None
        self.embedding_model = get_embedding(self.base_model, self.base_model.model.layers[1].mlp)
        self.internal_embeddings = {}
        self.external_embeddings = {}
        self.adapter_titles = {}

    def get_internal_embedding(self, batch):
        self.disable_lora()
        self.embedding_model.set_embedding_module(self.base_model.model.layers[24].mlp)
        embedding = self.embedding_model.get_input_embedding(batch['input_ids'], batch['attention_mask'])
        self.enable_lora()
        return embedding

    def get_external_embedding(self, passage_list):
        return get_Qwen3_embedding(passage_list)

    def add_lora(self, config, adapter_name):
        if not isinstance(config, MaskedLoraConfig):
            raise ValueError("add_lora expects a MaskedLoraConfig")
        if self.lora_model is None:
            self.lora_model = get_masked_lora_model(self.base_model, config, adapter_name=adapter_name)
            self.applied_target_modules = list(config.target_modules)
            if hasattr(self.lora_model, 'peft_config'):
                self.lora_model.peft_config[adapter_name] = config
            self.enable_lora()
            return
        if set(config.target_modules) != set(self.applied_target_modules):
            raise NotImplementedError("Adding adapters with different target_modules is not supported")
        for name, module in self.lora_model.model.named_modules():
            if isinstance(module, MaskedLoraLinear) and name in config.target_modules:
                if config.input_mask_size is not None:
                    module.input_mask_size = config.input_mask_size
                if config.output_mask_size is not None:
                    module.output_mask_size = config.output_mask_size
                module.is_standard_lora = (module.input_mask_size == module.in_features and
                                           module.output_mask_size == module.out_features)
                module.update_layer(
                    adapter_name=adapter_name,
                    r=config.r,
                    lora_alpha=config.lora_alpha,
                    lora_dropout=config.lora_dropout,
                    init_lora_weights=True,
                )
                module.set_adapter(adapter_name)
        if hasattr(self.lora_model, 'peft_config'):
            self.lora_model.peft_config[adapter_name] = config
        self.switch_lora(adapter_name)

    def switch_lora(self, adapter_name):
        try:
            if self.lora_model is not None:
                self.lora_model.set_adapter(adapter_name)
        except Exception:
            pass
        self.enable_lora()

    def enable_lora(self):
        if self.lora_model is not None:
            self.lora_model.enable_adapter_layers()

    def disable_lora(self):
        if self.lora_model is not None:
            self.lora_model.disable_adapter_layers()

    def save_adapters(self, save_directory):
        os.makedirs(save_directory, exist_ok=True)
        adapters_root = os.path.join(save_directory, 'adapters')
        os.makedirs(adapters_root, exist_ok=True)

        adapter_names = []
        module_names = []

        if getattr(self, 'lora_model', None) is None:
            print("No masked LoRA applied; nothing to save.")
        else:
            adapter_name_set = set()
            module_name_set = set()
            for name, module in self.lora_model.model.named_modules():
                if isinstance(module, MaskedLoraLinear):
                    module_name_set.add(name)
                    for a_name in module.lora_A.keys():
                        adapter_name_set.add(a_name)
            adapter_names = sorted(list(adapter_name_set))
            module_names = sorted(list(module_name_set))

            for adapter_name in adapter_names:
                for name in module_names:
                    module = dict(self.lora_model.model.named_modules()).get(name)
                    if not isinstance(module, MaskedLoraLinear):
                        continue
                    if adapter_name not in module.lora_A.keys():
                        continue
                    module_dir_name = name.replace('.', '__')
                    module_dir = os.path.join(adapters_root, adapter_name, module_dir_name)
                    os.makedirs(module_dir, exist_ok=True)
                    torch.save(module.lora_A[adapter_name].state_dict(), os.path.join(module_dir, 'lora_A.pt'))
                    torch.save(module.lora_B[adapter_name].state_dict(), os.path.join(module_dir, 'lora_B.pt'))

                    in_mask_tensor = None
                    out_mask_tensor = None
                    if hasattr(module, 'input_masks') and adapter_name in module.input_masks:
                        in_mask_tensor = module.input_masks[adapter_name]
                    elif hasattr(module, f'input_mask__{adapter_name}'):
                        in_mask_tensor = getattr(module, f'input_mask__{adapter_name}')
                    elif hasattr(module, 'input_mask'):
                        in_mask_tensor = module.input_mask

                    if hasattr(module, 'output_masks') and adapter_name in module.output_masks:
                        out_mask_tensor = module.output_masks[adapter_name]
                    elif hasattr(module, f'output_mask__{adapter_name}'):
                        out_mask_tensor = getattr(module, f'output_mask__{adapter_name}')
                    elif hasattr(module, 'output_mask'):
                        out_mask_tensor = module.output_mask

                    if in_mask_tensor is not None:
                        torch.save(in_mask_tensor.detach().cpu(), os.path.join(module_dir, 'input_mask.pt'))
                    if out_mask_tensor is not None:
                        torch.save(out_mask_tensor.detach().cpu(), os.path.join(module_dir, 'output_mask.pt'))

                    r_val = int(module.lora_A[adapter_name].out_features)
                    lora_alpha_val = int(getattr(module, 'lora_alpha', r_val))
                    lora_dropout_val = float(module.lora_dropout[adapter_name].p) if hasattr(module, 'lora_dropout') else 0.0
                    adapter_input_mask_size = int(module.lora_A[adapter_name].in_features)
                    adapter_output_mask_size = int(module.lora_B[adapter_name].out_features)
                    module_meta = {
                        'module_name': name,
                        'in_features': int(getattr(module, 'in_features', 0)),
                        'out_features': int(getattr(module, 'out_features', 0)),
                        'r': r_val,
                        'lora_alpha': lora_alpha_val,
                        'lora_dropout': lora_dropout_val,
                        'scaling': float(getattr(module, 'scaling', lora_alpha_val / max(r_val, 1))),
                        'input_mask_size': adapter_input_mask_size,
                        'output_mask_size': adapter_output_mask_size,
                        'is_standard_lora': bool(getattr(module, 'is_standard_lora', False)),
                    }
                    with open(os.path.join(module_dir, 'module_meta.json'), 'w') as f:
                        json.dump(module_meta, f, indent=2)

        if getattr(self, 'internal_embeddings', None):
            torch.save(self.internal_embeddings, os.path.join(save_directory, 'internal_embeddings.pt'))
        if getattr(self, 'external_embeddings', None):
            torch.save(self.external_embeddings, os.path.join(save_directory, 'external_embeddings.pt'))
        if getattr(self, 'adapter_titles', None):
            with open(os.path.join(save_directory, 'adapter_titles.json'), 'w') as f:
                json.dump(self.adapter_titles, f, indent=2)

        adapter_info = {
            'adapter_names': adapter_names,
            'dataset_name': self.dataset_name,
            'target_modules': getattr(self, 'applied_target_modules', None),
            'module_names': module_names,
            'has_internal_embeddings': bool(getattr(self, 'internal_embeddings', None)),
            'has_external_embeddings': bool(getattr(self, 'external_embeddings', None)),
        }
        with open(os.path.join(save_directory, 'adapter_info.json'), 'w') as f:
            json.dump(adapter_info, f, indent=2)
        print(f"Saved {len(adapter_names)} adapters to {save_directory}")

    def load_adapters(self, load_directory, start_index=0, num_adapters=986):
        adapters_root = os.path.join(load_directory, 'adapters')
        adapter_dirs = []
        if os.path.exists(adapters_root):
            for name in [f"lora_{i}" for i in range(start_index, start_index + num_adapters)]:
                if os.path.isdir(os.path.join(adapters_root, name)):
                    adapter_dirs.append(name)
                else:
                    print(f"  Skipping {name} (not found on disk)")
        else:
            print("No adapters/ directory found.")
            return

        adapters_to_load = adapter_dirs
        if len(adapters_to_load) == 0:
            print("No adapters to load.")
            return

        first_adapter = adapters_to_load[0]
        first_adapter_path = os.path.join(adapters_root, first_adapter)
        module_dir_names = [d for d in os.listdir(first_adapter_path)
                            if os.path.isdir(os.path.join(first_adapter_path, d))]
        if not module_dir_names:
            raise RuntimeError(f"No modules found under {first_adapter_path}")
        target_modules = [d.replace('__', '.') for d in module_dir_names]

        sample_module_dir = os.path.join(first_adapter_path, module_dir_names[0])
        with open(os.path.join(sample_module_dir, 'module_meta.json'), 'r') as f:
            sample_meta = json.load(f)
        r = int(sample_meta.get('r', 0))
        lora_alpha = float(sample_meta.get('lora_alpha', r))
        a_path = os.path.join(sample_module_dir, 'lora_A.pt')
        b_path = os.path.join(sample_module_dir, 'lora_B.pt')
        a_wt = torch.load(a_path, map_location='cpu')
        b_wt = torch.load(b_path, map_location='cpu')
        input_mask_size = list(a_wt.values())[0].shape[1]
        output_mask_size = list(b_wt.values())[0].shape[0]

        if getattr(self, 'lora_model', None) is None:
            bootstrap_config = MaskedLoraConfig(
                r=r, lora_alpha=lora_alpha, target_modules=target_modules,
                lora_dropout=0.0, bias="none",
                input_mask_size=input_mask_size, output_mask_size=output_mask_size,
                mask_strategy="first",
            )
            self.lora_model = get_masked_lora_model(self.base_model, bootstrap_config, adapter_name=first_adapter)
            self.applied_target_modules = list(target_modules)
            self.enable_lora()
        else:
            if set(self.applied_target_modules or []) != set(target_modules):
                raise RuntimeError("Target module mismatch")

        def _load_adapter_into_modules(adapter_name):
            adapter_path = os.path.join(adapters_root, adapter_name)
            for module_name in target_modules:
                module = dict(self.lora_model.model.named_modules()).get(module_name)
                if not isinstance(module, MaskedLoraLinear):
                    continue
                module_dir_name = module_name.replace('.', '__')
                module_dir = os.path.join(adapter_path, module_dir_name)
                with open(os.path.join(module_dir, 'module_meta.json'), 'r') as f:
                    meta = json.load(f)
                ar = int(meta.get('r', r))
                alpha = float(meta.get('lora_alpha', lora_alpha))
                scaling = float(meta.get('scaling', alpha / max(ar, 1)))

                a_state = torch.load(os.path.join(module_dir, 'lora_A.pt'), map_location='cpu')
                b_state = torch.load(os.path.join(module_dir, 'lora_B.pt'), map_location='cpu')

                if adapter_name not in module.lora_A.keys():
                    a_weight = list(a_state.values())[0]
                    b_weight = list(b_state.values())[0]
                    saved_in_mask = a_weight.shape[1]
                    saved_out_mask = b_weight.shape[0]
                    orig_in, orig_out = module.input_mask_size, module.output_mask_size
                    module.input_mask_size = saved_in_mask
                    module.output_mask_size = saved_out_mask
                    module.update_layer(
                        adapter_name=adapter_name, r=ar, lora_alpha=alpha,
                        lora_dropout=float(meta.get('lora_dropout', 0.0)),
                        init_lora_weights=True,
                    )
                    module.input_mask_size = orig_in
                    module.output_mask_size = orig_out

                module.lora_A[adapter_name].load_state_dict(a_state)
                module.lora_B[adapter_name].load_state_dict(b_state)

                input_mask_file = os.path.join(module_dir, 'input_mask.pt')
                output_mask_file = os.path.join(module_dir, 'output_mask.pt')
                if os.path.exists(input_mask_file) and os.path.exists(output_mask_file):
                    saved_input_mask = torch.load(input_mask_file, map_location='cpu').to(
                        module.base_layer.weight.device, dtype=torch.long)
                    saved_output_mask = torch.load(output_mask_file, map_location='cpu').to(
                        module.base_layer.weight.device, dtype=torch.long)
                    module.register_buffer(f"input_mask__{adapter_name}", saved_input_mask, persistent=False)
                    module.input_masks[adapter_name] = getattr(module, f"input_mask__{adapter_name}")
                    module.register_buffer(f"output_mask__{adapter_name}", saved_output_mask, persistent=False)
                    module.output_masks[adapter_name] = getattr(module, f"output_mask__{adapter_name}")
                module.scaling = scaling

        for adapter_name in adapters_to_load:
            _load_adapter_into_modules(adapter_name)
        self.switch_lora(adapters_to_load[0])

        try:
            internal_path = os.path.join(load_directory, 'internal_embeddings.pt')
            if os.path.exists(internal_path):
                self.internal_embeddings = torch.load(internal_path, map_location='cpu')
                self.internal_embeddings = {k: v for k, v in self.internal_embeddings.items() if k in adapters_to_load}
            external_path = os.path.join(load_directory, 'external_embeddings.pt')
            if os.path.exists(external_path):
                self.external_embeddings = torch.load(external_path, map_location='cpu')
                self.external_embeddings = {k: v for k, v in self.external_embeddings.items() if k in adapters_to_load}
        except Exception as e:
            print(f"Warning: Could not load embeddings: {e}")

        titles_path = os.path.join(load_directory, 'adapter_titles.json')
        if os.path.exists(titles_path):
            with open(titles_path) as f:
                all_titles = json.load(f)
            self.adapter_titles = {k: v for k, v in all_titles.items() if k in adapters_to_load}

        info_path = os.path.join(load_directory, 'adapter_info.json')
        if os.path.exists(info_path):
            with open(info_path) as f:
                info = json.load(f)
            if 'dataset_name' in info:
                self.dataset_name = info['dataset_name']

        print(f"Loaded adapters [{start_index}:{start_index + num_adapters}] -> {len(adapters_to_load)} adapters")

    def forward(self, *args, **kwargs):
        if self.lora_model is not None:
            return self.lora_model(*args, **kwargs)
        return self.base_model(*args, **kwargs)

    def generate(self, *args, **kwargs):
        if self.lora_model is not None:
            return self.lora_model.generate(*args, **kwargs)
        return self.base_model.generate(*args, **kwargs)

    def _extract_assistant_response(self, generated_text):
        start_token = "<|start_header_id|>assistant<|end_header_id|>"
        idx = generated_text.find(start_token)
        if idx == -1:
            return generated_text
        text = generated_text[idx + len(start_token):]
        return text.split("<|eot_id|>")[0]

    def get_best_matching_LoRA_internal_embedding(self, embedding, k=1, threshold=0):
        all_embeddings = np.stack(list(self.internal_embeddings.values()), axis=0)
        similarities = np.dot(all_embeddings, embedding)
        top_k_indices = np.argsort(similarities)[-k:][::-1]
        adapter_keys = list(self.internal_embeddings.keys())
        if threshold is None:
            threshold = 0
        if k == 1:
            return adapter_keys[top_k_indices[0]] if similarities[top_k_indices[0]] > threshold else None
        return [adapter_keys[idx] for idx in top_k_indices if similarities[idx] > threshold]

    def get_best_matching_LoRA_external_embedding(self, embedding, k=1, threshold=0):
        all_embeddings = np.stack(list(self.external_embeddings.values()), axis=0)
        similarities = np.dot(all_embeddings, embedding)
        top_k_indices = np.argsort(similarities)[-k:][::-1]
        adapter_keys = list(self.external_embeddings.keys())
        if threshold is None:
            threshold = 0
        if k == 1:
            return adapter_keys[top_k_indices[0]] if similarities[top_k_indices[0]] > threshold else None
        return [adapter_keys[idx] for idx in top_k_indices if similarities[idx] > threshold]

    def LoRA_retrieval(self, user_query, internal_embedding=True, threshold=0, k=1):
        if internal_embedding:
            embedding = self.get_internal_embedding(
                self.tokenizer(user_query, return_tensors="pt").to("cuda")).squeeze()
            lora_ids = self.get_best_matching_LoRA_internal_embedding(embedding, k=k)
        else:
            embedding = self.get_external_embedding(user_query).squeeze()
            lora_ids = self.get_best_matching_LoRA_external_embedding(embedding, threshold=threshold, k=k)
        if lora_ids is None:
            return None
        if not isinstance(lora_ids, list):
            lora_ids = [lora_ids]

        gen_kwargs = {"max_new_tokens": 150, "do_sample": False, "use_cache": False,
                      "pad_token_id": self.tokenizer.eos_token_id, "tokenizer": self.tokenizer}
        final_answers = []
        for lora_id in lora_ids:
            self.switch_lora(lora_id)
            title = self.adapter_titles.get(lora_id, None)
            prompt = make_recall_prompt(self.dataset_name, title=title)
            tokenized_prompt = self.tokenizer(prompt, return_tensors="pt").to("cuda")
            with torch.no_grad():
                outputs = self.lora_model.generate(**tokenized_prompt, **gen_kwargs)
            generated = self.tokenizer.batch_decode(outputs, skip_special_tokens=False)[0]
            final_answers.append(self._extract_assistant_response(generated))
        return final_answers

    def LoRA_generation_composition(self, user_query, internal_embedding=True, k=1):
        if internal_embedding:
            embedding = self.get_internal_embedding(
                self.tokenizer(user_query, return_tensors="pt").to("cuda")).squeeze()
            lora_ids = self.get_best_matching_LoRA_internal_embedding(embedding, k=k)
        else:
            embedding = self.get_external_embedding(user_query).squeeze()
            lora_ids = self.get_best_matching_LoRA_external_embedding(embedding, k=k)
        if not isinstance(lora_ids, (list, tuple)):
            lora_ids = [lora_ids]
        self.switch_lora(lora_ids[0])

        prompt = make_qa_prompt(user_query, dataset_name=self.dataset_name)
        tokenized_prompt = self.tokenizer(prompt, return_tensors="pt").to("cuda")
        gen_kwargs = {"max_new_tokens": 150, "do_sample": False, "use_cache": False,
                      "pad_token_id": self.tokenizer.eos_token_id, "tokenizer": self.tokenizer}
        with torch.no_grad():
            outputs = self.lora_model.generate(**tokenized_prompt, **gen_kwargs)
        generated = self.tokenizer.batch_decode(outputs, skip_special_tokens=False)[0]
        return self._extract_assistant_response(generated)

    def iRAG_generation(self, user_query, internal_embedding=True, threshold=0, k=1,
                        precomputed_embedding=None, max_qa_tokens=30):
        if precomputed_embedding is not None and not internal_embedding:
            lora_ids = self.get_best_matching_LoRA_external_embedding(
                precomputed_embedding, threshold=threshold, k=k)
            if lora_ids is None:
                return None
            if not isinstance(lora_ids, list):
                lora_ids = [lora_ids]
            gen_kwargs = {"max_new_tokens": 150, "do_sample": False, "use_cache": False,
                          "pad_token_id": self.tokenizer.eos_token_id, "tokenizer": self.tokenizer}
            retrieved_stories = []
            for lora_id in lora_ids:
                self.switch_lora(lora_id)
                title = self.adapter_titles.get(lora_id, None)
                prompt = make_recall_prompt(self.dataset_name, title=title)
                tokenized_prompt = self.tokenizer(prompt, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    outputs = self.lora_model.generate(**tokenized_prompt, **gen_kwargs)
                generated = self.tokenizer.batch_decode(outputs, skip_special_tokens=False)[0]
                retrieved_stories.append(self._extract_assistant_response(generated))
        else:
            retrieved_stories = self.LoRA_retrieval(user_query, internal_embedding=internal_embedding,
                                                    threshold=threshold, k=k)
        if retrieved_stories is None:
            return None
        if not isinstance(retrieved_stories, list):
            retrieved_stories = [retrieved_stories]
        context = "\n".join(retrieved_stories)

        prompt = make_qa_prompt(user_query, context=context, dataset_name=self.dataset_name)
        tokenized_prompt = self.tokenizer(prompt, return_tensors="pt").to("cuda")
        gen_kwargs = {"max_new_tokens": max_qa_tokens, "do_sample": False, "use_cache": True,
                      "pad_token_id": self.tokenizer.eos_token_id, "tokenizer": self.tokenizer}
        self.disable_lora()
        with torch.no_grad():
            outputs = self.lora_model.generate(**tokenized_prompt, **gen_kwargs)
        generated = self.tokenizer.batch_decode(outputs, skip_special_tokens=False)[0]
        return self._extract_assistant_response(generated)
