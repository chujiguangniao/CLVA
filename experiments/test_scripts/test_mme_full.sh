dataset_name="mme"
model="llava15"
# model="instructblip"
# model="qwenvl"
seed=42
sampling="greedy_search"

python ./eval/eval_mme.py \
--eval_type full \
--results_dir ./output/${dataset_name}/${model}_${dataset_name}_answers_baseline_seed${seed}_${sampling}/mme_answers 


# python ./eval/eval_mme.py \
# --eval_type full \
# --results_dir ./output/${dataset_name}/${model}_${dataset_name}_answers_vcd_seed${seed}/mme_answers


# python ./eval/eval_mme.py \
# --eval_type full \
# --results_dir ./output/${dataset_name}/${model}_${dataset_name}_answers_icd_seed${seed}/mme_answers


# python ./eval/eval_mme.py \
# --eval_type full \
# --results_dir ./output/${dataset_name}/${model}_${dataset_name}_answers_imccd_seed42_${sampling}/mme_answers

# python ./eval/eval_mme.py \
# --eval_type full \
# --results_dir ./soft_output/${dataset_name}/${model}_${dataset_name}_answers_scatr_seed${seed}_${sampling}/mme_answers

