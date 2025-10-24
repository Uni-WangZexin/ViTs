# echo "开始处理UCR数据集 (GPU 2)..."
# python ./public_ts_data/generate_json.py --input_dir ./public_ts_data/UCR --output_file ./public_ts_data/output_UCR.json --percentage 20 --window_size 200 --step_size 20 --resize 1
# CUDA_VISIBLE_DEVICES=4,5 python eval_public.py --model_path /root/saves/qwen2_5vl-7b/full/sft-stage2-new --data_path ./public_ts_data/output_UCR.json --output_path ./results/UCR_200_20_1.json --resize 1

# python ./public_ts_data/generate_json.py --input_dir ./public_ts_data/UCR --output_file ./public_ts_data/output_UCR.json --percentage 20 --window_size 400 --step_size 40 --resize 2
# CUDA_VISIBLE_DEVICES=4,5 python eval_public.py --model_path /root/saves/qwen2_5vl-7b/full/sft-stage2-new --data_path ./public_ts_data/output_UCR.json --output_path ./results/UCR_400_40_2.json --resize 2

# python ./public_ts_data/generate_json.py --input_dir ./public_ts_data/UCR --output_file ./public_ts_data/output_UCR.json --percentage 20 --window_size 100 --step_size 20 --resize 0.5
# CUDA_VISIBLE_DEVICES=4,5 python eval_public.py --model_path /root/saves/qwen2_5vl-7b/full/sft-stage2-new --data_path ./public_ts_data/output_UCR.json --output_path ./results/UCR_100_20_0.5.json --resize 0.5
# echo "UCR数据集处理完成"


python ./public_ts_data/generate_json.py --input_dir ./public_ts_data/UCR --output_file ./public_ts_data/output_UCR.json --percentage 20 --window_size 800 --step_size 800 --resize 4
CUDA_VISIBLE_DEVICES=4,5 python eval_public.py --model_path /root/EasyR1/checkpoints/easy_r1/qwen2_5_vl_7b_ts_grpo_freeze_vision_tower/global_step_95/actor/huggingface/ --data_path ./public_ts_data/output_UCR.json --output_path ./results/UCR_800_80_4.json --resize 4
echo "UCR数据集处理完成"
