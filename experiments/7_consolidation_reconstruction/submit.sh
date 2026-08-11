#!/bin/bash
#SBATCH --job-name=ely_emb_recall
#SBATCH --account=YOUR_ACCOUNT  # Change to your SLURM account
#SBATCH --partition=YOUR_PARTITION  # Change to your SLURM partition
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=2
#SBATCH --time=10:00:00
#SBATCH --mem=400G
#SBATCH --output=logs/emb_recall_%j.out
#SBATCH --error=logs/emb_recall_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=YOUR_EMAIL  # Change to your email

# Embedding-recall fine-tuning: ely_embedding_recall.py (single job, 2×H100).
#
# Training: --embedding_training_batch replaces theme-prompt training with
#   embedding injection at token 128018 (<|reserved_special_token_10|>).
#   Qwen3-Embedding-0.6B encodes passages on CPU; embeddings zero-padded to
#   4096 dim and injected into the input embedding tensor before the forward
#   pass. Normal autoregressive CE loss (no masked-AR). MLP-only LoRA.
#
# Dataset: wiki, N=1000 stories, 1 chunk (total_stories=1000).
# Hyperparams match april20_batch_reconstruction.sh:
#   lr=2.5e-5, batch=16, lora_r=2048, lora_alpha_factor=4096, epochs=9, eval_interval=2.
#
# Eval: Dataset_embedding_recall — same embedding injection, model.generate() → story.
#
# Output: ./output/embedding_recall/
#
# Override output base: export EMB_RECALL_OUTPUT_BASE=...

source ~/.bashrc
export PYTHONUNBUFFERED=1
export HUGGING_FACE_HUB_TOKEN=YOUR_TOKEN  # Change to your HF token
export HF_HUB_DISABLE_XET=1

export TORCH_DISTRIBUTED_TIMEOUT_SEC="${TORCH_DISTRIBUTED_TIMEOUT_SEC:-7200}"
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-7200}"

# Activate your environment (adjust for your system)
# module load python
conda activate YOUR_ENV  # Change to your conda environment

set -euo pipefail

DATA_PERM_SEED=0

OUTPUT_BASE="${EMB_RECALL_OUTPUT_BASE:-./output/embedding_recall}"
mkdir -p "${OUTPUT_BASE}/logs"

N=1000
NUM_CHUNKS=1
TOTAL_STORIES_POOL="${N}"

learning_rate="2.5e-5"
lr_tag="lr${learning_rate}"

batch_size=16
gradient_accumulation_steps=1
eff_global_batch=$((batch_size * gradient_accumulation_steps))

lora_r=2048
lora_alpha_factor=4096
num_train_epochs=21
epoch_eval_interval=4
eval_subset_qa=0

LORA_TGT="mlp.down_proj,mlp.up_proj,mlp.gate_proj"
TGT_TAG="mlp3"

OUTPUT_DIR="${OUTPUT_BASE}/wiki_stories${N}_tot${TOTAL_STORIES_POOL}_permSeed${DATA_PERM_SEED}_${lr_tag}_effgbs${eff_global_batch}_bs${batch_size}_ga${gradient_accumulation_steps}_${TGT_TAG}_r${lora_r}_ep${num_train_epochs}_evalint${epoch_eval_interval}_embrecall_v3"

echo "===== ely_embedding_recall at $(date) ====="
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"
echo "dataset=wiki  N=${N}  C=${NUM_CHUNKS} chunk  total_stories=${TOTAL_STORIES_POOL}"
echo "lr=${learning_rate}  batch=${batch_size}  lora_r=${lora_r}  epochs=${num_train_epochs}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"

cd /path/to/Continual_Episodic_Memory_LLM/experiments/7_consolidation_reconstruction  # Change to your repo path

COMMON=(
  --dataset_name wiki
  --no_of_stories "${N}"
  --total_stories "${TOTAL_STORIES_POOL}"
  --story_start_index 0
  --multistory_batch_training
  --num_train_epochs "${num_train_epochs}"
  --learning_rate "${learning_rate}"
  --lr_scheduler constant
  --lambda_l2 0.0
  --lambda_ewc 0.0
  --batch_size "${batch_size}"
  --gradient_accumulation_steps "${gradient_accumulation_steps}"
  --max_token_length 256
  --word_count_range 40 80
  --system_prompt
  --use_theme
  --epoch_sweep
  --epoch_eval_interval "${epoch_eval_interval}"
  --seed "${DATA_PERM_SEED}"
  --eval_subset_QA "${eval_subset_qa}"
  --output_dir "${OUTPUT_DIR}/"
  --embedding_training_batch
)

torchrun --standalone --nproc_per_node=2 ely_embedding_recall.py \
  --tuning_mode lora \
  --lora_r "${lora_r}" \
  --num_lora_layers 32 \
  --lora_indices "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31" \
  --lora_target_modules "${LORA_TGT}" \
  --lora_alpha_factor "${lora_alpha_factor}" \
  "${COMMON[@]}"

echo "===== job finished at $(date) ====="
echo "Results: ${OUTPUT_DIR}/dataset_wiki_results_*_epoch_sweep*.json"
