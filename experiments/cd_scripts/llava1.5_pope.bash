seed=${1:-42}
# dataset_name=${2:-"coco"}
# dataset_name=${2:-"aokvqa"}
dataset_name=${2:-"gqa"}

# type=${3:-"random"}
type=${3:-"popular"}
# type=${3:-"adversarial"}

model_path=${4:-"/Hugging-face/hub/llava-v1.5-7b"}
cd_alpha=${5:-3}
cd_beta=${6:-0.2}
noise_step=${7:-999}
# sampling=${8:-'sample'}
sampling=${9:-"beam_search"}
# sampling=${8:-'greedy_search'}
mask_mode=${9:-'imccd'}
if [[ $dataset_name == 'coco' || $dataset_name == 'aokvqa' ]]; then
  image_folder=../../Dataset/Coco/val2014
else
  image_folder=../../Dataset/gqa
fi




CUDA_VISIBLE_DEVICES=0 python ./eval/object_hallucination_vqa_llava.py \
--model-path ${model_path} \
--question-file ./data/POPE/${dataset_name}/${dataset_name}_pope_${type}.json \
--image-folder ${image_folder} \
--answers-file ./output/${dataset_name}/${type}/llava15_${dataset_name}_pope_${type}_answers_baseline_seed${seed}_${sampling}.jsonl \
--cd_alpha $cd_alpha \
--cd_beta $cd_beta \
--noise_step $noise_step \
--seed ${seed} \
--sampling ${sampling} \
--num_beams 1



# CUDA_VISIBLE_DEVICES=1 python ./eval/object_hallucination_vqa_llava.py \
# --model-path ${model_path} \
# --question-file ./data/POPE/${dataset_name}/${dataset_name}_pope_${type}.json \
# --image-folder ${image_folder} \
# --answers-file ./output/${dataset_name}/${type}/llava15_${dataset_name}_pope_${type}_answers_vcd_seed${seed}.jsonl \
# --cd_alpha $cd_alpha \
# --cd_beta $cd_beta \
# --use_cd \
# --noise_step $noise_step \
# --seed ${seed} \
# --sampling ${sampling} \
# --num_beams 1

# type="popular"
# CUDA_VISIBLE_DEVICES=1 python ./eval/object_hallucination_vqa_llava.py \
# --model-path ${model_path} \
# --question-file ./data/POPE/${dataset_name}/${dataset_name}_pope_${type}.json \
# --image-folder ${image_folder} \
# --answers-file ./output/${dataset_name}/${type}/llava15_${dataset_name}_pope_${type}_answers_icd_seed${seed}.jsonl \
# --cd_alpha 1 \
# --cd_beta $cd_beta \
# --use_cd \
# --use_icd \
# --noise_step $noise_step \
# --seed ${seed} \
# --sampling ${sampling} \
# --num_beams 1


# CUDA_VISIBLE_DEVICES=1 python ./eval/object_hallucination_vqa_llava.py \
# --model-path ${model_path} \
# --question-file ./data/POPE/${dataset_name}/${dataset_name}_pope_${type}.json \
# --image-folder ${image_folder} \
# --answers-file ./output/${dataset_name}/${type}/llava15_${dataset_name}_pope_${type}_answers_${mask_mode}_seed${seed}_${sampling}.jsonl \
# --cd_alpha $cd_alpha \
# --cd_beta $cd_beta \
# --use_cd \
# --use_mask \
# --mask_mode  imccd \
# --noise_step $noise_step \
# --seed ${seed} \
# --sampling ${sampling} \
# --num_beams 1

