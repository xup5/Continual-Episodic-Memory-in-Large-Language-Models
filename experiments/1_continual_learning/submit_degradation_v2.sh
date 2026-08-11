#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --account=YOUR_ACCOUNT  # Change to your SLURM account
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=72:00:00
#SBATCH --array=1-18
#SBATCH --job-name=cl_deg_v2

eval "$(conda shell.bash hook)"
conda activate YOUR_ENV  # Change to your conda environment

cd /path/to/Continual_Episodic_Memory_LLM  # Change to your repo path

PARAMS_FILE=experiments/1_continual_learning/degradation_v2_params.txt
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$PARAMS_FILE")
DATASET=$(echo "$LINE" | awk '{print $1}')
TUNING=$(echo "$LINE" | awk '{print $2}')
RANK=$(echo "$LINE" | awk '{print $3}')
CL_MODE=$(echo "$LINE" | awk '{print $4}')

echo "=== Task ${SLURM_ARRAY_TASK_ID}: dataset=${DATASET} tuning=${TUNING} rank=${RANK} cl_mode=${CL_MODE} ==="

python -u experiments/1_continual_learning/CL_degradation_v2.py \
    --dataset "${DATASET}" \
    --T 1000 \
    --eval_at "1,2,5,10,20,50,100,200,500,1000" \
    --tuning_mode "${TUNING}" \
    --lora_rank "${RANK}" \
    --lora_cl_mode "${CL_MODE}" \
    --seed 0
