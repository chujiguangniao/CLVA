
seed=${1:-42}
dataset_name=${2:-"coco"}
# dataset_name=${2:-"aokvqa"}
# dataset_name=${2:-"gqa"}
# type=${3:-"popular"}
type=${3:-"random"}
# type=${3:-"adversarial"}

model_path=${4:-"blip2_vicuna_instruct"}
# sampling=${5:-'sample'}
# sampling=${9:-"beam_search"}
sampling=${5:-'greedy_search'}

# 注意力加权参数
attention_weight_a1=${7:-15.0}        # 敏感区域增强系数
attention_weight_a2=${8:-0.1}        # 非敏感区域减弱系数

# 设置图像文件夹路径
if [[ $dataset_name == 'coco' || $dataset_name == 'aokvqa' ]]; then
  image_folder=../../Dataset/Coco/val2014
elif [[ $dataset_name == 'gqa' ]]; then
  image_folder=../../Dataset/gqa
fi






CUDA_VISIBLE_DEVICES=1 python ./soft_eval/scatr_pope_instructblip.py \
--model-path ${model_path} \
--image-folder ${image_folder} \
--question-file ./data/POPE/${dataset_name}/${dataset_name}_pope_${type}.json \
--answers-file ./soft_output/${dataset_name}/${type}/instructblip_${dataset_name}_pope_${type}_answers_scatr_seed${seed}_${sampling}.jsonl \
--use_semantic \
--attention_weight_a1 ${attention_weight_a1} \
--attention_weight_a2 ${attention_weight_a2} \
--seed ${seed} \
--sampling ${sampling} \
--temperature 1.0 \
--top_p 1.0 \
--num_beams 1




