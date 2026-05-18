seed=${1:-42}
dataset_name=${2:-"CHAIR"}
model_path=${3:-"/Hugging-face/hub/Qwen2.5-vl-7B"}
type=${3:-"random"}
cd_alpha=${4:-1.0}
cd_beta=${5:-0.1}
noise_step=${6:-500}
# sampling=${7:-'sample'}
# sampling=${9:-"beam_search"}
sampling=${9:-"greedy_search"}
mask_mode=${8:-'imccd'}
gamma=${9:-0.2}

# Dataset paths
image_folder="../../Dataset/Coco/val2014"


CUDA_VISIBLE_DEVICES=0 python ./eval/chair_eval_qwenvl.py \
--model-path ${model_path} \
--image-folder ${image_folder} \
--answers-file ./output/${dataset_name}/qwenvl_${dataset_name}_pope_${type}_answers_baseline_seed${seed}_${sampling}.jsonl \
--temperature 1.0 \
--top_p 1.0 \
--top_k 50 \
--cd_alpha $cd_alpha \
--cd_beta $cd_beta \
--gamma $gamma \
--noise-step $noise_step \
--seed ${seed} \
--sampling ${sampling} \
# --num_beams 1


# CUDA_VISIBLE_DEVICES=0 python ./eval/chair_eval_qwenvl.py \
# --model-path ${model_path} \
# --image-folder ${image_folder} \
# --answers-file ./output/${dataset_name}/qwenvl_${dataset_name}_pope_${type}_answers_imccd_seed${seed}_${sampling}.jsonl \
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



