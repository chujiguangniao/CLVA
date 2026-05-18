

seed=${1:-42}
dataset_name=${2:-"chair"}
type=${3:-"random"}
model_path=${4:-"/Hugging-face/hub/llava-v1.5-7b"}
# sampling=${5:-'sample'}
# sampling=${9:-"beam_search"}
sampling=${5:-'greedy_search'}

# 注意力加权参数

attention_weight_a1=${7:-15.0}        # 敏感区域增强系数
attention_weight_a2=${8:-0.1}        # 非敏感区域减弱系数

image_folder=${9:-"../../Dataset/Coco/val2014"}
# sampling=${10:-"sample"}
sampling=${10:-"greedy_search"}
# sampling=${10:-"beam_search"}



# 运行SCATR方法的chair评估脚本
CUDA_VISIBLE_DEVICES=0 python ./soft_eval/scatr_chair_llava.py \
--model-path ${model_path} \
--image-folder ${image_folder} \
--answers-file ./soft_output/${dataset_name}/llava15_${dataset_name}_pope_${type}_answers_scatr_seed${seed}_${sampling}.jsonl \
--use_semantic \
--attention_weight_a1 ${attention_weight_a1} \
--attention_weight_a2 ${attention_weight_a2} \
--seed ${seed} \
--sampling ${sampling} \
--num_beams 1




