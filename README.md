# CLVA: Cross-Layer  Visual  Anchors



## 🛠️ Installation

```bash
conda create -yn CLVA python=3.9
conda activate CLVA
cd CLVA
pip install -r requirements.txt
```

## 🚀 Quick Start

### Basic CLVA Inference

To run CLVA evaluation on POPE dataset with LLaVA 1.5:

```bash
cd experiments
bash soft_scripts/llava1.5_pope_scatr.bash
```

Or use the direct Python command:

```bash
cd experiments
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
```

## 📊 Evaluation

#### Running Baseline Evaluation

```bash
cd experiments
bash cd_scripts/llava1.5_pope.bash
```



#### Running POPE Evaluation

Edit and run the corresponding bash script:

```bash
cd experiments
bash soft_scripts/llava1.5_pope_scatr.bash
```

#### Parameters:
- `seed`: Random seed (default: 42)
- `dataset`: Dataset name (options: `coco`, `aokvqa`, `gqa`)
- `type`: POPE type (options: `random`, `popular`, `adversarial`)
- `model_path`: Path to the vision-language model
- `sampling`: Decoding method (options: `greedy_search`, `sample`)
- `attention_weight_a1`: B-value weighting coefficient (default: 15.0)
- `attention_weight_a2`: A-value weighting coefficient (default: 0.1)

#### Evaluate Results

After obtaining the answer files:

```bash
bash test_scripts/test_pope.sh
```



## 🙏 Acknowledgment

This work is built upon:
- [IMCCD](https://github.com/lijm48/IMCCD) - The baseline hallucination reduction method
- [VCD](https://github.com/DAMO-NLP-SG/VCD/) - Contrastive decoding for hallucination mitigation
- LLaVA, InstructBLIP, and Qwen-VL model architectures

