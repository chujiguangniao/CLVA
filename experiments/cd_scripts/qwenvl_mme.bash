seed=${1:-42}
dataset_name=${2:-"mme"}
model_path=${3:-"/Hugging-face/hub/Qwen-VL"}
cd_alpha=${4:-1.0}
cd_beta=${5:-0.1}
noise_step=${6:-500}
# sampling=${8:-'sample'}
# sampling=${9:-"beam_search"}
sampling=${8:-'greedy_search'}
mask_mode=${8:-'imccd'}
gamma=${9:-0.2}

# 数据集路径
image_folder=../../Dataset/MME_Benchmark_release_version/
question_file=../../Dataset/MME_Benchmark_release_version/mme_hallucination.jsonl



# CUDA_VISIBLE_DEVICES=0 python ./eval/mme_qwenvl.py \
# --model-path ${model_path} \
# --image-folder ${image_folder} \
# --task-folder ${task_folder} \
# --question-file ../../Dataset/MME_Benchmark_release_version/mme_hallucination.jsonl \
# --answers-file ./output/${dataset_name}/qwenvl_${dataset_name}_answers_baseline_seed${seed}_${sampling}.jsonl \
# --seed ${seed} \
# --sampling ${sampling} \
# --num_beams 1



# CUDA_VISIBLE_DEVICES=1 python ./eval/mme_qwenvl.py \
# --model-path ${model_path} \
# --image-folder ${image_folder} \
# --question-file ../../Dataset/MME_Benchmark_release_version/mme_hallucination.jsonl \
# --answers-file ./output/${dataset_name}/qwenvl_${dataset_name}_answers_imccd_seed${seed}_${sampling}.jsonl \
# --temperature 1.0 \
# --top_p 1.0 \
# --top_k 50 \
# --cd_alpha $cd_alpha \
# --cd_beta $cd_beta \
# --gamma $gamma \
# --noise-step $noise_step \
# --seed ${seed} \
# --sampling ${sampling} \
# --use_cd \
# --use_mask  \
# --mask_mode $mask_mode \
# --num_beams 1



# 运行结果分析脚本

# python ./eval/convert_answer_to_mme.py \
# --output_path "./output/${dataset_name}/qwenvl_${dataset_name}_answers_baseline_seed${seed}_${sampling}.jsonl" \
# --seed ${seed} \
# --log_path "./output/${dataset_name}/qwenvl_mme_answers_baseline_seed${seed}_${sampling}/"





python ./eval/convert_answer_to_mme.py \
--output_path "./output/${dataset_name}/qwenvl_${dataset_name}_answers_imccd_seed${seed}_${sampling}.jsonl" \
--seed ${seed} \
--log_path "./output/${dataset_name}/qwenvl_mme_answers_imccd_seed${seed}_${sampling}/"
