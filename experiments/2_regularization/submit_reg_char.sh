#!/bin/bash
#SBATCH --partition=kempner_h100        # Change to your GPU partition
#SBATCH --account=YOUR_ACCOUNT          # Change to your SLURM account
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --job-name=CL_reg_char

export HF_DATASETS_OFFLINE=1

# Change these paths to match your environment
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"  # Auto-detect repo root
cd "${REPO_DIR}/experiments/2_regularization"

# Activate your Python environment (e.g., conda activate gpt)
PYTHON=python  # Change if not using activated environment

PARAMS_FILE="${REPO_DIR}/experiments/2_regularization/params_reg_character.csv"
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$PARAMS_FILE")

DATASET=$(echo "$LINE" | cut -d',' -f1)
T=$(echo "$LINE" | cut -d',' -f2)
PROMPT_MODE=$(echo "$LINE" | cut -d',' -f3)
TUNING_MODE=$(echo "$LINE" | cut -d',' -f4)
SEED=$(echo "$LINE" | cut -d',' -f5)
LORA_RANK=$(echo "$LINE" | cut -d',' -f6)
LORA_CL_MODE=$(echo "$LINE" | cut -d',' -f7)
LAMBDA_L2=$(echo "$LINE" | cut -d',' -f8)
LAMBDA_EWC=$(echo "$LINE" | cut -d',' -f9)
OPD_KL_COEF=$(echo "$LINE" | cut -d',' -f10)
MAX_EPOCHS=$(echo "$LINE" | cut -d',' -f11)
MAX_EPOCHS=${MAX_EPOCHS:-200}

echo "=== Array task ${SLURM_ARRAY_TASK_ID}: dataset=${DATASET} T=${T} tuning=${TUNING_MODE} l2=${LAMBDA_L2} ewc=${LAMBDA_EWC} opd=${OPD_KL_COEF} seed=${SEED} max_ep=${MAX_EPOCHS} ==="

EXTRA_ARGS=""
if [ "${TUNING_MODE}" != "full" ]; then
    EXTRA_ARGS="--lora_rank ${LORA_RANK} --lora_cl_mode ${LORA_CL_MODE}"
fi

$PYTHON -u CL.py \
    --dataset "${DATASET}" \
    --T "${T}" \
    --prompt_mode "${PROMPT_MODE}" \
    --tuning_mode "${TUNING_MODE}" \
    --seed "${SEED}" \
    ${EXTRA_ARGS} \
    --lambda_l2 "${LAMBDA_L2}" \
    --lambda_ewc "${LAMBDA_EWC}" \
    --opd_kl_coef "${OPD_KL_COEF}" \
    --max_epochs "${MAX_EPOCHS}" \
    --all_chunks \
    --output_dir "${REPO_DIR}/results/CL/"
