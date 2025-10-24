# echo "开始处理AIOPS数据集 (GPU 1)..."
# python ./public_ts_data/generate_json.py --input_dir ./public_ts_data/AIOPS --output_file ./public_ts_data/output_AIOPS.json --percentage 20 --window_size 100 --step_size 20 --resize 0.5
# CUDA_VISIBLE_DEVICES=6,7 python eval_public.py --model_path /root/saves/qwen2_5vl-7b/full/sft-stage2-new --data_path ./public_ts_data/output_AIOPS.json --output_path ./results/AIOPS_100_20_0.5.json --resize 0.5

# python ./public_ts_data/generate_json.py --input_dir ./public_ts_data/AIOPS --output_file ./public_ts_data/output_AIOPS.json --percentage 20 --window_size 200 --step_size 200 --resize 1


# CUDA_VISIBLE_DEVICES=6,7 python eval_public.py --model_path /root/EasyR1/checkpoints/easy_r1/qwen2_5_vl_7b_ts_grpo_freeze_vision_tower/global_step_38/actor/huggingface/ --data_path ./public_ts_data/output_AIOPS.json --output_path ./results/AIOPS_200_20_1_new.json --resize 1
# echo "AIOPS数据集处理完成"

python ./public_ts_data/generate_json.py --input_dir ./public_ts_data/AIOPS --output_file ./public_ts_data/output_AIOPS.json --percentage 20 --window_size 100 --step_size 100 --resize 0.5
CUDA_VISIBLE_DEVICES=6,7 python eval_public.py --model_path /root/EasyR1/checkpoints/easy_r1/qwen2_5_vl_7b_ts_grpo_freeze_vision_tower_new_reward3/global_step_38/actor/huggingface/ --data_path ./public_ts_data/output_AIOPS.json --output_path ./results/AIOPS_100_100_0.5_new_newreward.json --resize 0.5
echo "AIOPS数据集处理完成"