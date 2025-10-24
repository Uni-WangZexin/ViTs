# echo "开始处理UCR数据集 (GPU 2)..."
# python ./public_ts_data/generate_json.py --input_dir ./public_ts_data/WSD --output_file ./public_ts_data/output_WSD.json --percentage 10 --window_size 200 --step_size 20 --resize 1
# CUDA_VISIBLE_DEVICES=2,3 python eval_public.py --model_path /root/saves/qwen2_5vl-7b/full/sft-stage2-new --data_path ./public_ts_data/output_WSD.json --output_path ./results/WSD_200_20_1.json --resize 1

# python ./public_ts_data/generate_json.py --input_dir ./public_ts_data/WSD --output_file ./public_ts_data/output_WSD.json --percentage 10 --window_size 400 --step_size 40 --resize 2
# CUDA_VISIBLE_DEVICES=2,3 python eval_public.py --model_path /root/saves/qwen2_5vl-7b/full/sft-stage2-new --data_path ./public_ts_data/output_WSD.json --output_path ./results/WSD_400_40_2.json --resize 2

# python ./public_ts_data/generate_json.py --input_dir ./public_ts_data/WSD --output_file ./public_ts_data/output_WSD.json --percentage 10 --window_size 200 --step_size 200 --resize 1



# CUDA_VISIBLE_DEVICES=2,3 python eval_public.py --model_path /root/EasyR1/checkpoints/easy_r1/qwen2_5_vl_7b_ts_grpo_freeze_vision_tower/global_step_38/actor/huggingface/ --data_path ./public_ts_data/output_WSD.json --output_path ./results/WSD_200_20_1_new.json --resize 1
# echo "UCR数据集处理完成"

CUDA_VISIBLE_DEVICES=2,3 python eval_public.py --model_path /root/EasyR1/checkpoints/easy_r1/qwen2_5_vl_7b_ts_grpo_freeze_vision_tower_new_reward3/global_step_38/actor/huggingface/  --data_path ./public_ts_data/output_WSD.json --output_path ./results/WSD_200_20_1_new_newreward.json --resize 1
echo "UCR数据集处理完成"