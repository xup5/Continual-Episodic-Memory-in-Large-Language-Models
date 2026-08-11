#!/bin/bash
# Retrain Ely's direct QA LoRA experiments with checkpoint saving.
# 4 conditions × 2 datasets = 8 jobs. No eval (train-only + save merged checkpoint).
# Exactly reproduces Ely's May 20 config: r=2048, alpha=4096, 32 layers MLP, 9 epochs, lr=2.5e-5, bs=16.

SCRIPT="$(cd "$(dirname "$0")" && pwd)/ely_CL_QA.py"
CKPT_BASE="./output/checkpoints/direct_qa"  # Change to your checkpoint path
LOG_DIR="./logs/$(date +%Y-%m-%d)"
mkdir -p "$LOG_DIR" "$CKPT_BASE"

COMMON_ARGS="--tuning_mode lora \
    --num_lora_layers 32 \
    --lora_indices 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31 \
    --lora_target_modules mlp.down_proj,mlp.up_proj,mlp.gate_proj \
    --lora_r 2048 \
    --lora_alpha_factor 4096 \
    --no_of_stories 1000 \
    --total_stories 1000 \
    --learning_rate 2.5e-5 \
    --batch_size 16 \
    --num_train_epochs 9 \
    --word_count_range 40 80 \
    --max_token_length 256 \
    --system_prompt \
    --use_theme \
    --multistory_batch_training \
    "

for DS in wiki character_new; do
    for COND in A B C D; do
        JOB_NAME="dqa_${DS}_cond${COND}"
        COND_ARGS=""

        case $COND in
            A) COND_ARGS="" ;;
            B) COND_ARGS="--paraphrases" ;;
            C) COND_ARGS="--paraphrases --five_train_other_QA" ;;
            D) COND_ARGS="--paraphrases --five_train_other_QA --masked_AR --masked_ar_t 0.45 --masked_ar_t_mode fixed --masked_ar_mask_id 128013 --masked_duplicate_n 3" ;;
        esac

        # Per-condition checkpoint dir to avoid overwrites
        COND_CKPT="${CKPT_BASE}/cond${COND}"
        mkdir -p "$COND_CKPT"

        # Output dir for JSON results (train-only, no eval)
        OUT_DIR="./output/direct_qa_retrain/${DS}/cond${COND}"
        mkdir -p "$OUT_DIR"

        SBATCH_FILE="/tmp/sbatch_${JOB_NAME}.sh"
        cat > "$SBATCH_FILE" << EOFSCRIPT
#!/bin/bash
#SBATCH --job-name=${JOB_NAME}
#SBATCH --partition=YOUR_PARTITION  # Change to your SLURM partition
#SBATCH --account=YOUR_ACCOUNT  # Change to your SLURM account
#SBATCH --gres=gpu:2
#SBATCH --mem=80G
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --output=${LOG_DIR}/${JOB_NAME}_%j.out
#SBATCH --error=${LOG_DIR}/${JOB_NAME}_%j.err
#SBATCH --export=NONE

source /etc/profile
source ~/.bashrc
eval "\$(conda shell.bash hook)"
conda activate gpt
cd /path/to/Continual_Episodic_Memory_LLM  # Change to your repo path

torchrun --standalone --nproc_per_node=2 ${SCRIPT} \\
    ${COMMON_ARGS} \\
    --save_checkpoint_dir ${COND_CKPT} \\
    --dataset_name ${DS} \\
    --output_dir ${OUT_DIR} \\
    ${COND_ARGS}
EOFSCRIPT

        command sbatch "$SBATCH_FILE"
        echo "Submitted: $JOB_NAME"
    done
done
