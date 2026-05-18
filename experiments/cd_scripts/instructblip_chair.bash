seed=${1:-42}
dataset_name=${2:-"chair"}
type=${3:-"random"}
model_path=${4:-"/Hugging-face/hub/instructblip_vicuna_7b"}
cd_alpha=${5:-1}
cd_beta=${6:-0.3}
noise_step=${7:-999}
image_folder=${8:-"../../Dataset/Coco/val2014"}
# sampling=${9:-"sample"}
sampling=${9:-"greedy_search"}
# sampling=${9:-"beam_search"}

CUDA_VISIBLE_DEVICES=0 python ./eval/chair_eval_instructblip.py \
--model-path ${model_path} \
--image-folder ${image_folder} \
--answers-file ./output/${dataset_name}/instructblip_${dataset_name}_pope_${type}_answers_baseline_seed${seed}_${sampling}.jsonl \
--cd_alpha $cd_alpha \
--cd_beta $cd_beta \
--noise_step $noise_step \
--seed ${seed} \
--sampling ${sampling} \
--num_beams 1



# CUDA_VISIBLE_DEVICES=1  python ./eval/chair_eval_instructblip.py \
# --model-path ${model_path} \
# --image-folder ${image_folder} \
# --answers-file ./output/${dataset_name}/instructblip_${dataset_name}_pope_${type}_answers_vcd_seed${seed}_${sampling}.jsonl \
# --use_cd \
# --cd_alpha $cd_alpha \
# --cd_beta $cd_beta \
# --mask_mode attention \
# --noise_step $noise_step \
# --seed ${seed} \
# --sampling ${sampling} \
# --num_beams 1



# CUDA_VISIBLE_DEVICES=1  python ./eval/chair_eval_instructblip.py \
# --model-path ${model_path} \
# --image-folder ${image_folder} \
# --answers-file ./output/${dataset_name}/instructblip_${dataset_name}_pope_${type}_answers_icd_seed${seed}_${sampling}.jsonl \
# --use_icd \
# --use_cd \
# --cd_alpha $cd_alpha \
# --cd_beta $cd_beta \
# --mask_mode attention \
# --noise_step $noise_step \
# --seed ${seed} \
# --sampling ${sampling} \
# --num_beams 1




# CUDA_VISIBLE_DEVICES=0 python ./eval/chair_eval_instructblip.py \
# --model-path ${model_path} \
# --image-folder ${image_folder} \
# --answers-file ./output/${dataset_name}/instructblip_${dataset_name}_pope_${type}_answers_imccd_seed${seed}_${sampling}.jsonl \
# --use_cd \
# --cd_alpha $cd_alpha \
# --cd_beta $cd_beta \
# --use_mask \
# --mask_mode imccd \
# --noise_step $noise_step \
# --seed ${seed} \
# --sampling ${sampling} \
# --num_beams 1

