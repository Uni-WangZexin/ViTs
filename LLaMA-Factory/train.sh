# llamafactory-cli train examples/train_full/qwen2_5vl_full_sft.yaml
# python eval_syn_new_ts.py --model_path /root/saves/qwen2_5vl-7b/full/sft-stage2-new/ --data_path ./data/sft-zscore-eval.json --output_path ./results/syn_full_sft.json 
# rm -rf /root/saves/qwen2_5vl-7b/full/sft-stage2-new/


# llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_freeze_vit.yaml
# python eval_syn_new_ts.py --model_path /root/saves/qwen2_5vl-7b/full/sft-stage2-new-freeze-vit/ --data_path ./data/sft-zscore-eval.json --output_path ./results/syn_full_sft_freeze_vit.json 
# rm -rf /root/saves/qwen2_5vl-7b/full/sft-stage2-new-freeze-vit/

# llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_freeze_llm.yaml
# python eval_syn_new_ts.py --model_path /root/saves/qwen2_5vl-7b/full/sft-stage2-new-freeze-llm/ --data_path ./data/sft-zscore-eval.json --output_path ./results/syn_full_sft_freeze_llm.json 
# rm -rf /root/saves/qwen2_5vl-7b/full/sft-stage2-new-freeze-llm/


# cd ts_new
# python generate_sft_data.py
# cd ..
# llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_stage1_freeze_llm.yaml
# llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_stage2_2.yaml
# python eval_syn_new_ts.py --model_path /root/saves/qwen2_5vl-7b/full/sft-stage2-new/ --data_path ./data/sft-zscore-eval.json --output_path ./results/syn_full_sft_stage1_stage2_1freezellm.json
# # python eval_syn_new_ts.py --model_path /root/Qwen/Qwen2.5-VL-7B-Instruct --data_path ./data/sft-zscore-eval.json --output_path ./results/syn_naive.json 
# # python eval_syn_new_ts.py --model_path /root/saves/qwen2_5vl-7b/full/sft-stage1-new-freeze-llm --data_path ./data/sft-zscore-eval.json --output_path ./results/syn_stage1_freeze_llm.json 
# rm -rf /root/saves/qwen2_5vl-7b/full/sft-stage1-new-freeze-llm/

# llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_stage1.yaml
# llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_stage2.yaml
# python eval_syn_new_ts.py --model_path /root/saves/qwen2_5vl-7b/full/sft-stage2-new/ --data_path ./data/sft-zscore-eval.json --output_path ./results/syn_full_sft_stage1_stage2.json


# rm -rf /root/saves/qwen2_5vl-7b/full/sft-stage1-new-freeze-llm/
# rm -rf /root/saves/qwen2_5vl-7b/full/sft-stage2-new/

# llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_stage1_freeze_llm.yaml
# llamafactory-cli train examples/train_full/qwen2_5vl_full_sft.yaml
# python eval_syn.py --model_path /root/saves/qwen2_5vl-7b/full/sft-stage2-new/ --data_path ./data/sft-zscore-eval.json --output_path ./results/syn_full_sft_stage1_freeze_llm_stage2.json 
# rm -rf /root/saves/qwen2_5vl-7b/full/sft-stage1-new-freeze-llm/
# rm -rf /root/saves/qwen2_5vl-7b/full/sft-stage2-new/



# llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_only_stage2.yaml
# python eval_syn_new_ts.py --model_path /root/saves/qwen2_5vl-7b/full/sft-only-stage2 --data_path ./data/sft-zscore-eval.json --output_path ./results/syn_full_sft_only_stage2.json


# python eval_syn_new_ts.py --model_path /root/Qwen/Qwen2.5-VL-7B-Instruct --data_path ./data/sft-text-zscore-eval.json --output_path ./results/syn_full_sft_only_stage2_text.json
# llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_only_stage2_text.yaml
# python eval_syn_new_ts.py --model_path /root/saves/qwen2_5vl-7b/full/sft-only-stage2-text --data_path ./data/sft-text-zscore-eval.json --output_path ./results/syn_full_sft_only_stage2_text.json



# llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_stage1.yaml
# llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_stage2.yaml


# python eval_syn_new_ts.py --model_path /root/EasyR1/checkpoints/easy_r1/qwen2_5_vl_7b_ts_grpo/global_step_45/actor/huggingface --data_path ./data/sft-zscore-eval.json --output_path ./results/syn_full_sft_stage1_stage2_rlstage3.json
# python eval_syn_new_ts.py --model_path /root/EasyR1/checkpoints/easy_r1/qwen2_5_vl_7b_ts_grpo_freeze_vision_tower/global_step_45/actor/huggingface --data_path ./data/sft-zscore-eval.json --output_path ./results/syn_full_sft_stage1_stage2_rlfreezevisonstage3.json

# llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_only_stage2_dynamiclength.yaml
# python eval_syn_new_ts.py --model_path /root/saves/qwen2_5vl-7b/full/sft-only-stage2-dynamiclength/ --data_path ./data/sft-zscore-eval.json --output_path ./results/syn_full_sft_only_stage2_dynamiclength.json




# python eval_syn_new_ts.py --model_path /root/EasyR1/checkpoints/easy_r1/qwen2_5_vl_7b_ts_grpo_freeze_vision_tower/global_step_95/actor/huggingface/ --data_path ./data/sft-zscore-fix-eval.json --output_path ./results/syn_full_sft_stage1_stage2_stage3freezevision.json
# python eval_syn_new_ts.py --model_path /root/EasyR1/checkpoints/easy_r1/qwen2_5_vl_7b_ts_grpo/global_step_95/actor/huggingface/ --data_path ./data/sft-zscore-fix-eval.json --output_path ./results/syn_full_sft_stage1_stage2_stage3.json


# llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_stage1.yaml
# # /root/saves/qwen2_5vl-7b/full/sft-stage1-new
# llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_stage2.yaml
# # /root/saves/qwen2_5vl-7b/full/sft-stage2-new
# python eval_syn_new_ts.py --model_path /root/saves/qwen2_5vl-7b/full/sft-stage2-new --data_path ./data/sft-zscore-fix-eval.json --output_path ./results/syn_full_sft_stage1_stage2.json
# rm -rf /root/saves/qwen2_5vl-7b/full/sft-stage1-new
# # rm -rf /root/saves/qwen2_5vl-7b/full/sft-stage2-new


# llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_stage1_freeze_llm.yaml
# # /root/saves/qwen2_5vl-7b/full/sft-stage1-new-freeze-llm
# llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_stage2_2.yaml
# # /root/saves/qwen2_5vl-7b/full/sft-stage2-new
# python eval_syn_new_ts.py --model_path /root/saves/qwen2_5vl-7b/full/sft-stage2-new2 --data_path ./data/sft-zscore-fix-eval.json --output_path ./results/syn_full_sft_stage1[freezellm]_stage2.json
# rm -rf /root/saves/qwen2_5vl-7b/full/sft-stage1-new-freeze-llm
# # rm -rf /root/saves/qwen2_5vl-7b/full/sft-stage2-new

# llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_only_stage2.yaml
# # /root/saves/qwen2_5vl-7b/full/sft-only-stage2
# python eval_syn_new_ts.py --model_path /root/saves/qwen2_5vl-7b/full/sft-only-stage2 --data_path ./data/sft-zscore-fix-eval.json --output_path ./results/syn_full_sft_only_stage2.json
# rm -rf /root/saves/qwen2_5vl-7b/full/sft-only-stage2

# # llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_only_stage2_text.yaml
# # # /root/saves/qwen2_5vl-7b/full/sft-only-stage2-text
# # python eval_syn_new_ts.py --model_path /root/saves/qwen2_5vl-7b/full/sft-only-stage2-text --data_path ./data/sft-text-zscore-eval.json --output_path ./results/syn_full_sft_only_stage2_text.json
# # rm -rf /root/saves/qwen2_5vl-7b/full/sft-only-stage2-text

# llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_only_stage2_dynamiclength.yaml
# # /root/saves/qwen2_5vl-7b/full/sft-only-stage2-dynamiclength
# python eval_syn_new_ts.py --model_path /root/saves/qwen2_5vl-7b/full/sft-only-stage2-dynamiclength --data_path ./data/sft-zscore-fix-eval.json --output_path ./results/syn_full_sft_only_stage2_dynamiclength.json
# rm -rf /root/saves/qwen2_5vl-7b/full/sft-only-stage2-dynamiclength

# python eval_syn_new_ts.py --model_path /root/Qwen/Qwen2.5-VL-7B-Instruct --data_path ./data/sft-zscore-fix-eval.json --output_path ./results/syn_naive.json
# # python eval_syn_new_ts.py --model_path /root/Qwen/Qwen2.5-VL-7B-Instruct --data_path ./data/sft-text-zscore-eval.json --output_path ./results/syn_naive_text.json


# llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_stage1.yaml
# # /root/saves/qwen2_5vl-7b/full/sft-stage1-new
# llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_stage2.yaml
# rm -rf /root/saves/qwen2_5vl-7b/full/sft-stage1-new

# cd ../EasyR1
# conda activate rl
# bash examples/qwen2_5_vl_7b_ts_grpo.sh
# bash examples/qwen2_5_vl_7b_ts_grpo_2.sh



llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_stage1.yaml
# /root/saves/qwen2_5vl-7b/full/sft-stage1-new
llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_stage2.yaml
# /root/saves/qwen2_5vl-7b/full/sft-stage2-new
python eval_syn_new_ts.py --model_path /root/saves/qwen2_5vl-7b/full/sft-stage2-new --data_path ./data/sft-zscore-fix-eval.json --output_path ./results/syn_full_sft_stage1_stage2.json
rm -rf /root/saves/qwen2_5vl-7b/full/sft-stage1-new
# rm -rf /root/saves/qwen2_5vl-7b/full/sft-stage2-new

llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_stage1_freeze_llm.yaml
# /root/saves/qwen2_5vl-7b/full/sft-stage1-new-freeze-llm
llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_stage2_2.yaml
# /root/saves/qwen2_5vl-7b/full/sft-stage2-new
python eval_syn_new_ts.py --model_path /root/saves/qwen2_5vl-7b/full/sft-stage2-new2 --data_path ./data/sft-zscore-fix-eval.json --output_path ./results/syn_full_sft_stage1[freezellm]_stage2.json
rm -rf /root/saves/qwen2_5vl-7b/full/sft-stage1-new-freeze-llm
# rm -rf /root/saves/qwen2_5vl-7b/full/sft-stage2-new2




llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_only_stage2.yaml
# /root/saves/qwen2_5vl-7b/full/sft-only-stage2
python eval_syn_new_ts.py --model_path /root/saves/qwen2_5vl-7b/full/sft-only-stage2 --data_path ./data/sft-zscore-fix-eval.json --output_path ./results/syn_full_sft_only_stage2.json
rm -rf /root/saves/qwen2_5vl-7b/full/sft-only-stage2

llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_only_stage2_text.yaml
# /root/saves/qwen2_5vl-7b/full/sft-only-stage2-text
python eval_syn_new_ts.py --model_path /root/saves/qwen2_5vl-7b/full/sft-only-stage2-text --data_path ./data/sft-text-zscore-eval.json --output_path ./results/syn_full_sft_only_stage2_text.json
rm -rf /root/saves/qwen2_5vl-7b/full/sft-only-stage2-text


llamafactory-cli train examples/train_full/qwen2_5vl_full_sft_only_stage2_dynamiclength.yaml
# /root/saves/qwen2_5vl-7b/full/sft-only-stage2-dynamiclength
python eval_syn_new_ts.py --model_path /root/saves/qwen2_5vl-7b/full/sft-only-stage2-dynamiclength --data_path ./data/sft-zscore-fix-eval.json --output_path ./results/syn_full_sft_only_stage2_dynamiclength.json
rm -rf /root/saves/qwen2_5vl-7b/full/sft-only-stage2-dynamiclength

# python eval_syn_new_ts.py --model_path /root/Qwen/Qwen2.5-VL-7B-Instruct --data_path ./data/sft-zscore-fix-eval.json --output_path ./results/syn_naive.json
# python eval_syn_new_ts.py --model_path /root/.cache/modelscope/hub/models/Qwen/Qwen2.5-VL-32B-Instruct --data_path ./data/sft-zscore-fix-eval.json --output_path ./results/syn_naive.json


cd ../EasyR1
conda activate rl
bash examples/qwen2_5_vl_7b_ts_grpo.sh
bash examples/qwen2_5_vl_7b_ts_grpo_2.sh
bash examples/qwen2_5_vl_7b_ts_grpo_3.sh


python eval_syn_new_ts.py --model_path /root/EasyR1/checkpoints/easy_r1/qwen2_5_vl_7b_ts_grpo_freeze_vision_tower_new_reward/global_step_38/actor/huggingface/  --data_path ./data/sft-zscore-fix-eval.json --output_path ./results/syn_full_sft_stage1_stage2_stage3_newreward.json