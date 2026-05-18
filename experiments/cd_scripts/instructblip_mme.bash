seed=${1:-42}
dataset_name=${2:-"mme"}
model=${3:-"instructblip"}
model_path=${4:-"/Hugging-face/hub/instructblip_vicuna_7b"}

cd_alpha=${5:-0.5}
cd_beta=${6:-0.5}
noise_step=${7:-500}
# sampling=${8:-'sample'}
sampling=${9:-"beam_search"}
# sampling=${8:-'greedy_search'}
mask_mode=${9:-'imccd'}

image_folder=../../Dataset/MME_Benchmark_release_version/

# CUDA_VISIBLE_DEVICES=0 python ./eval/mme_instructblip.py \
# --model-path ${model_path} \
# --question-file ../../Dataset/MME_Benchmark_release_version/mme_hallucination.jsonl \
# --image-folder ${image_folder} \
# --answers-file ./output/${dataset_name}/instructblip_${dataset_name}_answers_baseline_seed${seed}_${sampling}.jsonl \
# --seed ${seed} \
# --sampling ${sampling} \
# --num_beams 1




# CUDA_VISIBLE_DEVICES=0 python ./eval/mme_instructblip.py \
# --model-path ${model_path} \
# --question-file ../../Dataset/MME_Benchmark_release_version/mme_hallucination.jsonl \
# --image-folder ${image_folder} \
# --cd_alpha $cd_alpha \
# --cd_beta $cd_beta \
# --use_cd \
# --noise_step $noise_step \
# --answers-file ./output/${dataset_name}/instructblip_${dataset_name}_answers_vcd_seed${seed}_${sampling}.jsonl \
# --seed ${seed} \
# --sampling ${sampling} \
# --num_beams 1



# CUDA_VISIBLE_DEVICES=0 python ./eval/mme_instructblip.py \
# --model-path ${model_path} \
# --question-file ../../Dataset/MME_Benchmark_release_version/mme_hallucination.jsonl \
# --image-folder ${image_folder} \
# --cd_alpha $cd_alpha \
# --cd_beta $cd_beta \
# --use_cd \
# --use_icd \
# --noise_step $noise_step \
# --answers-file ./output/${dataset_name}/instructblip_${dataset_name}_answers_icd_seed${seed}_${sampling}.jsonl \
# --seed ${seed} \
# --sampling ${sampling} \
# --num_beams 1


# CUDA_VISIBLE_DEVICES=0 python ./eval/mme_instructblip.py \
# --model-path ${model_path} \
# --question-file ../../Dataset/MME_Benchmark_release_version/mme_hallucination.jsonl \
# --image-folder ${image_folder} \
# --answers-file ./output/${dataset_name}/instructblip_${dataset_name}_answers_imccd_seed${seed}_${sampling}.jsonl \
# --cd_alpha $cd_alpha \
# --cd_beta $cd_beta \
# --use_cd \
# --use_mask \
# --mask_mode  imccd \
# --noise_step $noise_step \
# --seed ${seed} \
# --sampling ${sampling} \
# --num_beams 1








python ./eval/convert_answer_to_mme.py \
--output_path ./output/${dataset_name}/instructblip_${dataset_name}_answers_baseline_seed${seed}_${sampling}.jsonl \
--seed ${seed} \
--log_path ./output/${dataset_name}/instructblip_${dataset_name}_answers_baseline_seed${seed}_${sampling}/ \



# python ./eval/convert_answer_to_mme.py \
# --output_path ./output/${dataset_name}/instructblip_${dataset_name}_answers_vcd_seed${seed}_${sampling}.jsonl \
# --seed ${seed} \
# --log_path ./output/${dataset_name}/instructblip_${dataset_name}_answers_vcd_seed${seed}_${sampling}/ \


# python ./eval/convert_answer_to_mme.py \
# --output_path ./output/${dataset_name}/instructblip_${dataset_name}_answers_icd_seed${seed}_${sampling}.jsonl \
# --seed ${seed} \
# --log_path ./output/${dataset_name}/instructblip_${dataset_name}_answers_icd_seed${seed}_${sampling}/ \


# python ./eval/convert_answer_to_mme.py \
# --output_path ./output/${dataset_name}/instructblip_${dataset_name}_answers_imccd_seed${seed}_${sampling}.jsonl \
# --seed ${seed} \
# --log_path ./output/${dataset_name}/instructblip_${dataset_name}_answers_imccd_seed${seed}_${sampling}/ \
