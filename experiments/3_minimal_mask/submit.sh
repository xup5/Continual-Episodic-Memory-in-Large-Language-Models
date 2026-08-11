#!/bin/bash
#SBATCH --job-name=minimal_mask
#SBATCH --account=YOUR_ACCOUNT  # Change to your SLURM account
#SBATCH --partition=kempner_requeue
#SBATCH --constraint=h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --time=0-20:00
#SBATCH --mem=200G
#SBATCH --array=0-12
#SBATCH --mail-type=END
#SBATCH --mail-user=YOUR_EMAIL  # Change to your email

echo "started"

module purge
module load python

eval "$(conda shell.bash hook)"
conda activate YOUR_ENV  # Change to your conda environment

which python

cd /path/to/Continual_Episodic_Memory_LLM  # Change to your repo path

layers=(0 1 4 7 10 13 16 19 22 25 28 30 31)
layer=${layers[$SLURM_ARRAY_TASK_ID]}

python experiments/3_minimal_mask/minimal_mask.py \
    --dataset_name wiki \
    --layer_idx $layer \
    --module_name "model.layers.{}.mlp.down_proj" \
    --learning_rate 0.01