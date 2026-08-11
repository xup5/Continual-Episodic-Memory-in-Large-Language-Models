#!/bin/bash
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT  # Change to your SLURM account
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00

eval "$(conda shell.bash hook)"
conda activate YOUR_ENV  # Change to your conda environment

cd /path/to/Continual_Episodic_Memory_LLM  # Change to your repo path

python experiments/1_continual_learning/CL.py \
    --dataset "${DATASET}" \
    --T "${T}" \
    --prompt_mode "${PROMPT_MODE}" \
    --tuning_mode "${TUNING_MODE}" \
    --seed "${SEED}" \
    ${GPT_JUDGE:+--gpt_judge} \
    ${API_BACKEND:+--api_backend "${API_BACKEND}"} \
    ${N_GEN_SAMPLES:+--n_gen_samples "${N_GEN_SAMPLES}"}
