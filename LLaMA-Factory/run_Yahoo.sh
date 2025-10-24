#!/bin/bash

# 并行执行不同数据集的评估任务
# 每个数据集使用不同的GPU
# python eval_syn_new_ts.py --model_path /root/Qwen/Qwen2.5-VL-7B-Instruct --data_path ./data/sft-zscore-eval.json --output_path ./results/syn_naive.json 


# echo "开始处理Yahoo数据集 (GPU 0)..."
# python ./public_ts_data/generate_json.py --input_dir ./public_ts_data/Yahoo --output_file ./public_ts_data/output_yahoo.json --percentage 50 --window_size 200 --step_size 20 --resize 1
# CUDA_VISIBLE_DEVICES=0,1 python eval_public.py --model_path /root/saves/qwen2_5vl-7b/full/sft-stage2-new --data_path ./public_ts_data/output_yahoo.json --output_path ./results/yahoo_200_20_1.json --resize 1

# python ./public_ts_data/generate_json.py --input_dir ./public_ts_data/Yahoo --output_file ./public_ts_data/output_yahoo.json --percentage 50 --window_size 100 --step_size 100 --resize 0.5
# CUDA_VISIBLE_DEVICES=0,1 python eval_public.py --model_path /root/EasyR1/checkpoints/easy_r1/qwen2_5_vl_7b_ts_grpo_freeze_vision_tower/global_step_38/actor/huggingface/ --data_path ./public_ts_data/output_yahoo.json --output_path ./results/yahoo_100_100_0.5_new.json --resize 0.5
# echo "Yahoo数据集处理完成"
python ./public_ts_data/generate_json.py --input_dir ./public_ts_data/Yahoo --output_file ./public_ts_data/output_yahoo.json --percentage 50 --window_size 50 --step_size 50 --resize 0.25

CUDA_VISIBLE_DEVICES=0,1 python eval_public.py --model_path /root/EasyR1/checkpoints/easy_r1/qwen2_5_vl_7b_ts_grpo_freeze_vision_tower_new_reward3/global_step_38/actor/huggingface/ --data_path ./public_ts_data/output_yahoo.json --output_path ./results/yahoo_50_50_0.25_new_newreward.json --resize 0.25
echo "Yahoo数据集处理完成"

