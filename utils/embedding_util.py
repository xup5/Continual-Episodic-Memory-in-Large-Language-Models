import torch
import torch.nn.functional as F
import gc

from torch import Tensor
from transformers import AutoTokenizer, AutoModel

QWEN3_MODEL = "Qwen/Qwen3-Embedding-0.6B"


class get_embedding:
    def __init__(self, model, embedding_module):
        self.model = model
        self.embedding_module = embedding_module

    def set_embedding_module(self, embedding_module):
        self.embedding_module = embedding_module

    def get_input_embedding(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **kwargs):
        self.embedding = None
        attention_mask_copy = attention_mask.clone()
        def hook(module, args, kwargs, output):
            hidden_states = kwargs.get("hidden_states", args[0] if args else None)
            if hidden_states is None:
                return
            embedding = hidden_states  # [batch, seq, dim]
            attention_mask_copy[:,0] = 0  # exclude the first token (<|start_of_sentence|>)
            masked_output = embedding * attention_mask_copy.unsqueeze(-1)
            mean_embedding = torch.mean(masked_output, dim=1)
            mean_embedding = mean_embedding / torch.norm(mean_embedding, dim=1, keepdim=True)
            # Convert to float32 before converting to numpy to handle bfloat16
            self.embedding = mean_embedding.detach().cpu().to(torch.float32).numpy()

        handle = self.embedding_module.register_forward_hook(hook, with_kwargs=True)
        with torch.no_grad():
            model_output = self.model(input_ids, attention_mask=attention_mask, **kwargs)
        handle.remove()
        torch.cuda.empty_cache()
        gc.collect()

        return self.embedding


def last_token_pool(last_hidden_states: Tensor,
                 attention_mask: Tensor) -> Tensor:
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


def get_Qwen3_embedding(documents):
    input_texts = documents

    tokenizer = AutoTokenizer.from_pretrained(QWEN3_MODEL, padding_side='left')
    model = AutoModel.from_pretrained(QWEN3_MODEL).cuda()

    max_length = 8192

    batch_dict = tokenizer(
        input_texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    batch_dict.to(model.device)
    outputs = model(**batch_dict)
    embeddings = last_token_pool(outputs.last_hidden_state, batch_dict['attention_mask'])

    # normalize embeddings
    embeddings = F.normalize(embeddings, p=2, dim=1)

    output = embeddings.float().cpu().detach().numpy()

    del model, tokenizer, batch_dict, outputs, embeddings
    torch.cuda.empty_cache()

    return output
