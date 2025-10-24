#!/bin/bash

set -x

export PYTHONUNBUFFERED=1

# MODEL_PATH=/root/Qwen/Qwen2.5-VL-7B-Instruct  # replace it with your local file path
MODEL_PATH=/root/saves/qwen2_5vl-7b/full/sft-stage2-new/

python3 -m verl.trainer.main \
    config=examples/config.yaml \
    data.train_files=/root/EasyR1/data/rl-zscore.parquet \
    data.val_files=/root/EasyR1/data/rl-zscore-eval.parquet \
    data.format_prompt=./examples/format_prompt/tsad.jinja \
    worker.actor.model.model_path=${MODEL_PATH} \
    worker.rollout.tensor_parallel_size=1 \
    worker.actor.model.freeze_vision_tower=false \
    worker.reward.reward_function=./examples/reward_function/tsad.py:compute_score \
    trainer.experiment_name=qwen2_5_vl_7b_ts_grpo \
    trainer.n_gpus_per_node=8
