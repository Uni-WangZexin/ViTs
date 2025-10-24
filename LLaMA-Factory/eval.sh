
python eval_syn_new_ts.py --model_path /root/EasyR1/checkpoints/easy_r1/qwen2_5_vl_7b_ts_grpo/global_step_38/actor/huggingface/ --data_path ./data/sft-zscore-fix-eval.json --output_path ./results/sft_full_sft_stage1_stage2_stage3.json
python eval_syn_new_ts.py --model_path /root/EasyR1/checkpoints/easy_r1/qwen2_5_vl_7b_ts_grpo_freeze_vision_tower/global_step_38/actor/huggingface/ --data_path ./data/sft-zscore-fix-eval.json --output_path ./results/sft_full_sft_stage1_stage2_stage3freezevision.json


# python eval_syn_new_ts.py --model_path /root/Qwen/Qwen2.5-VL-7B-Instruct --data_path ./data/sft-zscore-fix-eval.json --output_path ./results/syn_naive_7B.json
# python eval_syn_new_ts.py --model_path /root/.cache/modelscope/hub/models/Qwen/Qwen2___5-VL-32B-Instruct --data_path ./data/sft-zscore-fix-eval.json --output_path ./results/syn_naive_32B.json
# python eval_syn_new_ts.py --model_path /root/.cache/modelscope/hub/models/Qwen/Qwen2___5-VL-72B-Instruct --data_path ./data/sft-zscore-fix-eval.json --output_path ./results/syn_naive_72B.json

