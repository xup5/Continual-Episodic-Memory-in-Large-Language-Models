#!/bin/bash
#SBATCH --job-name=train_mega_char
#SBATCH --account=YOUR_ACCOUNT  # Change to your SLURM account
#SBATCH --partition=kempner_requeue
#SBATCH --constraint=h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --time=3-00:00:00
#SBATCH --mem=200G

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

eval "$(conda shell.bash hook)"
conda activate YOUR_ENV  # Change to your conda environment

which python
echo "started at $(date)"

cd /path/to/Continual_Episodic_Memory_LLM  # Change to your repo path

python experiments/4_gated_lora/train_MEGa_masked.py \
    --dataset_name character_new \
    --lora_r 2 \
    --layer_idx 10 \
    --mask_size 60 \
    --mask_strategy random \
    --learning_rate 0.05 \
    --num_train_epochs 1000 \
    --seed 72 \
    --resume_from 0

echo "finished at $(date)"
