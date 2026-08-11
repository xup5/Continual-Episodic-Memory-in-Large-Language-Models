# condE — exp20_ki (Knowledge-Instruct) augmentation condition

Added by rsiegelmann (2026-07-05) for the "Direct QA after consolidation" figure.
Backups of the pre-change files: `ely_CL_QA.py.pre_exp20_20260705.bak`,
`../../utils/dataset_util.py.pre_exp20_20260705.bak`.

## What it is
`--exp20_ki` adds condition **E**: the exp20 f50q30 "augmentation-only" recipe =
KI-facts (facts from passage+paraphrases, cap 50, prompts_per_fact=3) + 30 unrelated QA
+ paraphrase/passage reconstruction + name-drill. All training hyperparameters identical
to conditions A–D. Implemented in `ely_CL_QA.py` (DatasetKIFacts, `_get_training_dataloader_exp20_ki`)
and `utils/dataset_util.py` (EXP20_* prompt tables, `exp20_build_facts_list`,
`exp20_select_unrelated_qa`, `exp20_extract_name_description`).

## How to run (mirror submit.sh COMMON_ARGS, add --exp20_ki)
  # N=1000, reserve 20 donor stories to keep unrelated-QA leak-free (see below):
  torchrun --standalone --nproc_per_node=2 ely_CL_QA.py \
      --tuning_mode lora --num_lora_layers 32 \
      --lora_indices 0,1,...,31 --lora_target_modules mlp.down_proj,mlp.up_proj,mlp.gate_proj \
      --lora_r 2048 --lora_alpha_factor 4096 \
      --dataset_name wiki --no_of_stories 980 --total_stories 980 --seed 0 \
      --learning_rate 2.5e-5 --batch_size 16 --num_train_epochs 9 \
      --word_count_range 40 80 --max_token_length 256 \
      --system_prompt --use_theme --multistory_batch_training \
      --exp20_ki --epoch_sweep --evaluate_QA --no_gpt_judge \
      --save_checkpoint_dir <ckpt> --output_dir <out>
  # N=1: same but --no_of_stories 1 (fan out over stories via --seed / story_start_index).

## IMPORTANT — QA-leak fix (reserved donors)
The "30 unrelated QA" must come from stories OUTSIDE the eval batch. At N=1 that's automatic.
At N=1000, set --no_of_stories 980 (NOT 1000): stories 980-999 become QA-donors (outside eval),
and `exp20_select_unrelated_qa` sources the 30 QA from them (leak-free). Using 1000 makes it fall
back to within-batch QA → every eval story's QA is trained → bogus ~98% memorization. Verified fix.

## Full record
rsiegelmann's working copy + all run/rescore/plot scripts + STATUS.md:
  /n/home02/rsiegelmann/mega_consolidation_ki/


## UPDATE (2026-07-06): N=1000 unrelated QA now from OUT-OF-DATASET donors
Supersedes the reserve-donor (--no_of_stories 980) instruction above. The 30 unrelated QA at
N=1000 are now drawn from a fixed set of 20 held-out stories OUTSIDE the 1000
(data/heldout_episodes_{wiki,character}.json), so you consolidate the FULL 1000 stories:
    --no_of_stories 1000 --total_stories 1000   (with --exp20_ki)
exp20_select_unrelated_qa auto-routes to the external donor pool at N=1000 (verified leak=0);
N=1 is unchanged (uses within-dataset external stories, per-story isolation). Donor JSONs must be
present in data/. Regenerate donors from the larger wiki set / Elias backup if needed.
