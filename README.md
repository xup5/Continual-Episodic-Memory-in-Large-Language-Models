# Continual Episodic Memory in Large Language Models

Code and data for the paper:

**Continual Episodic Memory in Large Language Models**
Xu Pan\*, Ely Hahami\*, Roy Siegelmann, Haim Sompolinsky

## Overview

This repository implements a complementary learning system (CLS) for LLMs that enables continual acquisition, recall, and consolidation of episodic memories. Each episode is stored in a dedicated masked low-rank adapter (masked LoRA) requiring only ~2 parameters per token. A gating mechanism based on embedding similarity routes incoming cues to the correct adapter. Stored memories can be consolidated into the base model's weights for long-term retention.

**Base model:** LLaMA 3.1-8B-Instruct (`meta-llama/Meta-Llama-3.1-8B-Instruct`)
**Embedding model:** Qwen3-Embedding-0.6B (`Qwen/Qwen3-Embedding-0.6B`)

## Repository Structure

```
.
├── data/                          # Datasets and construction code
│   ├── README.md                          # Dataset documentation
│   ├── wiki_dataset.json                  # 1,000 Wikipedia passages with QA pairs
│   ├── character_dataset.json             # 1,000 character narratives with QA pairs
│   ├── character_profiles/                # Character framework templates
│   └── construction/                      # Dataset construction pipelines
│       ├── wiki_craw_2026.ipynb               # Wikipedia crawling
│       ├── clean_and_build_wiki_1000_long.py  # Cleaning and filtering
│       ├── generate_wiki_QA.py                # QA pair generation
│       ├── generate_paraphrases.py             # Paraphrase generation
│       ├── filter_datasets.py                 # QA filtering (stale / iRAG N=1 fail)
│       ├── generate_character_frameworks.py   # Extension: generate more characters
│       └── generate_elias_stories_from_framework.py  # Character story generation
│
├── experiments/                   # Experiment code, ordered by paper sections
│   ├── 1_continual_learning/      # Section 2.1: Catastrophic forgetting (Figs 1, S1)
│   ├── 2_regularization/          # Section 2.2: Regularization baselines (Fig 2)
│   ├── 3_minimal_mask/            # Section 2.4: Masked LoRA capacity (Fig 4)
│   ├── 4_gated_lora/              # Section 2.5: Gated LoRA recall (Figs 5, 6)
│   ├── 5_embedding_analysis/      # Section 2.5: Embedding routing analysis (Fig 6)
│   ├── 6_irag/                    # Section 2.6: Internal RAG pipeline (Fig 7)
│   ├── 7_consolidation_reconstruction/  # Section 2.7: Consolidation recall (Fig 8)
│   └── 8_consolidation_qa/        # Section 2.8: Consolidation QA (Fig 9)
│
├── evaluation/                    # Shared evaluation modules
│   ├── reconstruction_eval.py         # LLM-as-judge for reconstruction quality
│   └── qa_eval.py                     # LLM-as-judge for QA accuracy + failure mode analysis
│
├── utils/                         # Shared utilities
│   ├── dataset_util.py                # Dataset loading and prompt formatting
│   ├── embedding_util.py             # Qwen3 embedding computation
│   ├── masked_lora_util.py           # Masked LoRA implementation
│   ├── MEGa_masked.py                # MEGa adapter wrapper (train/recall/routing)
│   ├── eval_util.py                  # Benchmark evaluation (perplexity, MMLU)
│   └── dataset_adapter.py            # Unified dataset loader for embedding analysis
│
└── figures/                       # Plotting scripts for all figures
```

## Datasets

### Wikipedia Dataset (`wiki_dataset.json`)
- 1,000 Wikipedia passages published after the model's training cutoff (2026)
- Passage length: 76.8 +/- 9.6 tokens
- Each entry contains: title, original text, cleaned text, QA pairs, 10 paraphrases
- QA pairs are filtered to exclude questions the base model already answers (stale) and questions where iRAG at N=1 fails (question quality issues)

### Character Dataset (`character_dataset.json`)
- 1,000 autobiographical episodes of a fictional character (Elias Zhang)
- Passage length: 95.1 +/- 12.7 tokens
- Spanning ages 15-70 (1960-2015), with recurring people, places, and themes
- Each entry contains: theme, story, year, age, QA pairs, 10 paraphrases
- Same QA filtering criteria as wiki

## Experiments

Experiments are organized to match the order they appear in the paper.

### 1. Continual Learning (Figs 1, S1)
Sequential fine-tuning on up to 1,000 episodes. Compares full-parameter vs. LoRA training.

```bash
# Train T=100 sequential episodes, full fine-tuning
python experiments/1_continual_learning/CL.py \
    --dataset wiki --T 100 --tuning_mode full --seed 0

# LoRA variant (all MLP layers, rank 4, merge mode)
python experiments/1_continual_learning/CL.py \
    --dataset wiki --T 100 --tuning_mode lora_all_mlp \
    --lora_rank 4 --lora_cl_mode merge --seed 0

# Degradation evaluation (benchmarks during training)
python experiments/1_continual_learning/CL_degradation_v2.py \
    --dataset wiki --T 1000 --tuning_mode full --seed 0
```

### 2. Regularization (Fig 2)
L2, EWC, and OPD regularization sweeps on continual fine-tuning.

```bash
# L2 regularization
python experiments/1_continual_learning/CL.py \
    --dataset wiki --T 100 --tuning_mode full --lambda_l2 0.01

# EWC regularization
python experiments/1_continual_learning/CL.py \
    --dataset wiki --T 100 --tuning_mode full --lambda_ewc 100

# On-policy distillation
python experiments/1_continual_learning/CL.py \
    --dataset wiki --T 100 --tuning_mode full \
    --opd_kl_coef 1.0 --opd_steps 10
```

### 3. Minimal Mask Capacity (Fig 4)
Binary search for the minimum mask size that enables perfect single-episode recall.

```bash
python experiments/3_minimal_mask/minimal_mask.py \
    --layer 10 --target_type mlp.down_proj --lora_rank 2
```

### 4. Gated LoRA: Training and Recall (Figs 5, 6)
Train masked LoRA adapters for 1,000 episodes and evaluate recall.

```bash
# Train adapters (wiki)
python experiments/4_gated_lora/train_MEGa_masked.py \
    --dataset wiki --rank 2 --layer 10 --initial_mask_size 45 \
    --n_stories 1000 --seed 72

# Evaluate question-based recall sweep
python experiments/4_gated_lora/score_question_recall_sweep.py \
    --dataset wiki --checkpoint_dir <adapter_checkpoint_dir>
```

### 5. Embedding Analysis (Fig 6)
Compute and cache Qwen3 embeddings, analyze routing accuracy.

### 6. Internal RAG (Fig 7)
Two-stage pipeline: adapter reconstruction + base model QA.

```bash
# Evaluate iRAG on wiki (N=1000)
python experiments/6_irag/eval_qa_wiki_chunked.py \
    --n_stories 1000 --checkpoint_dir <adapter_dir> --chunk_id 0

# Score with GPT judge
python experiments/6_irag/score_qa_judge_v2.py \
    --input_file <eval_output.json>
```

### 7. Consolidation: Reconstruction (Fig 8, S2)
Batch fine-tuning with embedding injection to transfer memories into base weights.

```bash
# Train with embedding injection and noise augmentation
torchrun --nproc_per_node=2 \
    experiments/7_consolidation_reconstruction/ely_embedding_recall.py \
    --dataset wiki --embedding_training_batch \
    --embedding_noise_std_max 0.0389
```

### 8. Consolidation: Direct QA (Fig 9)
Train consolidated model to answer questions directly from parameters.

```bash
# Condition A (passage only)
torchrun --nproc_per_node=2 \
    experiments/8_consolidation_qa/ely_CL_QA.py \
    --dataset wiki --epochs 9

# Condition B (+ paraphrases)
torchrun --nproc_per_node=2 \
    experiments/8_consolidation_qa/ely_CL_QA.py \
    --dataset wiki --epochs 9 --paraphrases

# Condition C (+ masked reconstruction)
torchrun --nproc_per_node=2 \
    experiments/8_consolidation_qa/ely_CL_QA.py \
    --dataset wiki --epochs 9 --paraphrases \
    --masked_AR --masked_ar_t 0.45 --masked_ar_t_mode fixed \
    --masked_ar_mask_id 128013 --masked_duplicate_n 3
```

## Evaluation

### Reconstruction Judge
LLM-as-judge that evaluates free-form passage reconstruction by decomposing into informational aspects (wiki) or narrative slots (character) and scoring each 0-1.

### QA Judge
Binary correctness judge: returns 1 if the answer matches the reference in meaning (synonyms, paraphrases, abbreviations all count); returns 0 only if the core fact is fundamentally wrong or the answer is empty.

Both judges use AWS Bedrock as the LLM backend.

## Requirements

- Python 3.10+
- PyTorch 2.0+
- transformers
- peft
- numpy
- scikit-learn (for plotting)
- lm_eval (for benchmark evaluation)
- Access to LLaMA 3.1-8B-Instruct weights
- Access to Qwen3-Embedding-0.6B weights

## Hardware

Experiments were run on NVIDIA H100 GPUs. Key resource requirements:
- Masked LoRA training: 1 GPU, 200G RAM, ~3 days for 1,000 episodes
- Continual learning: 1 GPU, 64-128G RAM, 12-72h depending on T
- Consolidation (embedding/QA): 2 GPUs, 80-400G RAM, 6-10h
- Evaluation/scoring: CPU only (LLM judge via API)
