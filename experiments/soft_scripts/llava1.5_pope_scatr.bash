

seed=${1:-42}
dataset_name=${2:-"coco"}
# dataset_name=${2:-"aokvqa"}
# dataset_name=${2:-"gqa"}
type=${3:-"random"}
# type=${3:-"popular"}
# type=${3:-"adversarial"}
model_path=${4:-"/Hugging-face/hub/llava-v1.5-7b"}
# sampling=${5:-'sample'}
# sampling=${9:-"beam_search"}
sampling=${5:-'greedy_search'}

# 注意力加权参数
attention_weight_a1=${8:-15.0}        # B值加权系数
attention_weight_a2=${9:-0.1}        # A值加权系数

if [[ $dataset_name == 'coco' || $dataset_name == 'aokvqa' ]]; then
  image_folder=../../Dataset/Coco/val2014
else
  image_folder=../../Dataset/gqa
fi







# 运行评估脚本scatr（基于语义方向的双向注意力调控）
CUDA_VISIBLE_DEVICES=0 python ./soft_eval/scatr_pope_llava.py \
--model-path ${model_path} \
--image-folder ${image_folder} \
--question-file ./data/POPE/${dataset_name}/${dataset_name}_pope_${type}.json \
--answers-file ./soft_output/${dataset_name}/${type}/llava15_${dataset_name}_pope_${type}_answers_scatr_seed${seed}_${sampling}.jsonl \
--use_semantic \
--attention_weight_a1 ${attention_weight_a1} \
--attention_weight_a2 ${attention_weight_a2} \
--seed ${seed} \
--sampling ${sampling} \
--num_beams 1


