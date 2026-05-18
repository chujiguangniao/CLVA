



# 基础参数设置
seed=${1:-42}
dataset_name=${2:-"mme"}
model_path=${3:-"/Hugging-face/hub/llava-v1.5-7b"}
# sampling=${4:-'sample'}
# sampling=${9:-"beam_search"}
sampling=${5:-'greedy_search'}
# 注意力加权参数

attention_weight_a1=${8:-15.0}        # B值加权系数
attention_weight_a2=${9:-0.1}        # A值加权系数

# 数据集路径 - 参考llava1.5_mme.bash的路径设置
image_folder=../../Dataset/MME_Benchmark_release_version/
question_file=../../Dataset/MME_Benchmark_release_version/mme_hallucination.jsonl








# 运行评估脚本scatr（基于语义方向的双向注意力调控）
# CUDA_VISIBLE_DEVICES=1 python ./soft_eval/scatr_mme_llava.py \
# --model-path ${model_path} \
# --image-folder ${image_folder} \
# --question-file ${question_file} \
# --answers-file ./soft_output/${dataset_name}/llava15_${dataset_name}_answers_scatr_seed${seed}_${sampling}_4.jsonl \
# --use_semantic \
# --attention_weight_a1 ${attention_weight_a1} \
# --attention_weight_a2 ${attention_weight_a2} \
# --seed ${seed} \
# --sampling ${sampling} \
# --num_beams 1









# 运行结果分析脚本
python ./eval/convert_answer_to_mme.py \
--output_path "./soft_output/${dataset_name}/llava15_${dataset_name}_answers_scatr_seed${seed}_${sampling}.jsonl" \
--seed ${seed} \
--log_path "./soft_output/${dataset_name}/llava15_mme_answers_scatr_seed${seed}_${sampling}/"

