dataset_name="coco"
# dataset_name="aokvqa"
# dataset_name="gqa"

type="random"
# type="popular"
# type="adversarial"

# model="qwenvl"
model="llava15"
# model="instructblip"

seed=42
# sampling="sample"
# sampling=${9:-"beam_search"}
sampling="greedy_search"

# results_file="${model}_${dataset_name}_pope_${type}_answers_imccd_seed${seed}_${sampling}.jsonl"
# results_file="${model}_${dataset_name}_pope_${type}_answers_baseline_seed${seed}_${sampling}.jsonl"
# results_file="${model}_${dataset_name}_pope_${type}_answers_icd_seed${seed}.jsonl"
# results_file="${model}_${dataset_name}_pope_${type}_answers_vcd_seed${seed}.jsonl"
results_file="${model}_${dataset_name}_pope_${type}_answers_scatr_seed${seed}_${sampling}_4.jsonl"


echo ${results_file}
#scatr
python ./eval/eval_pope.py \
--gen_files ./soft_output/${dataset_name}/${type}/${results_file} \
--gt_files ./data/POPE/${dataset_name}/${dataset_name}_pope_${type}.json

# baseline
# python ./eval/eval_pope.py \
# --gen_files ./output/${dataset_name}/${type}/${results_file} \
# --gt_files ./data/POPE/${dataset_name}/${dataset_name}_pope_${type}.json



