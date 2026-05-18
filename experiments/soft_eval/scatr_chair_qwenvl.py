import argparse
import torch
import os
import json
from tqdm import tqdm
import shortuuid
import sys
import os
import random
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llava.utils import disable_torch_init
from PIL import Image
from transformers import set_seed,AutoTokenizer,AutoModelForCausalLM
from Qwen_VL.modeling_qwen import QWenLMHeadModel
from llava.mm_utils import process_images

# 导入SCATR注意力机制
from scatr.model_integration_qwenvl import apply_scatr_to_model
# 导入Clearsight注意力机制
from clearsight.model_integration_qwen_clearsight import apply_clearsight_to_model


def eval_model(args):
    # 模型加载
    disable_torch_init()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载Qwen-VL模型
    model_path = os.path.expanduser(args.model_path)
    model_name = 'qwen-vl'
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tokenizer.padding_side = 'left'
    tokenizer.pad_token_id = tokenizer.eod_id
    
    model = QWenLMHeadModel.from_pretrained(
        model_path,
        device_map="cuda",
        trust_remote_code=True
    ).eval()
    
    # 应用SCATR注意力机制
    if args.use_semantic:
        model = apply_scatr_to_model(
            model,
            attention_weight_a1=args.attention_weight_a1,
            attention_weight_a2=args.attention_weight_a2,
        )
        print("已应用SCATR注意力机制")
    

    
    # 加载图像文件和注释
    img_files = os.listdir(args.image_folder)
    random.shuffle(img_files)
    with open(os.path.expanduser(args.image_folder + '/../annotations/instances_val2014.json'), 'r') as f:
        lines = f.readlines()
    coco_anns = json.loads(lines[0])

    img_dict = {}

    categories = coco_anns["categories"]
    category_names = [c["name"] for c in categories]
    category_dict = {int(c["id"]): c["name"] for c in categories}
    for img_info in coco_anns["images"]:
        img_dict[img_info["id"]] = {"name": img_info["file_name"], "anns": []}

    for ann_info in coco_anns["annotations"]:
        img_dict[ann_info["image_id"]]["anns"].append(
            category_dict[ann_info["category_id"]]
        )
    
    # 创建输出目录
    os.makedirs(os.path.dirname(args.answers_file), exist_ok=True)
    
    ans_file = open(args.answers_file, "w")
    
    for idx in tqdm(range(500)):
        if idx == 500:
            break
        img_file = img_files[idx]
        img_id = int(img_file.split(".jpg")[0][-6:])
        img_info = img_dict[img_id]     
        assert img_info["name"] == img_file
        img_anns = set(img_info["anns"])
        img_save = {}
        img_save["image_id"] = img_id
        image_path = os.path.join(args.image_folder, img_file)
        
        # 设置问题
        qs = "Please describe this image in detail."
        
        # 处理输入
        question = '<img>{}</img>{} Answer:'.format(image_path, qs)
        input_ids = tokenizer([question], return_tensors='pt', padding='longest')
        len_input_ids = input_ids.input_ids.shape[1]

        # 获取图像token的位置
        _, image_token_indices = torch.where(input_ids.input_ids == model.config.visual['image_start_id'])
        
        # 加载并处理图像
        image_tensor = Image.open(image_path).convert("RGB")
        image_tensor = model.transformer.visual.image_transform(image_tensor).unsqueeze(0).to(model.device)

        # 设置key_pos
        key_pos = [{"image_token_start": image_token_indices,  "image_token_end": image_token_indices + 1 - len_input_ids}]
        
        with torch.inference_mode():
            generate_args = dict(
                input_ids=input_ids.input_ids.cuda(),
                attention_mask=input_ids.attention_mask.cuda(),
                max_new_tokens=128,
                min_new_tokens=1,
                length_penalty=1,
                num_return_sequences=1,
                output_hidden_states=True,
                use_cache=True,
                pad_token_id=tokenizer.eod_id,
                eos_token_id=tokenizer.eod_id,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                images=image_tensor,
                key_pos=key_pos,
            )
            
            # 根据采样策略设置参数
            if args.sampling == 'sample':
                generate_args.update(do_sample=True)
            elif args.sampling == 'greedy_search':
                assert args.num_beams == 1, 'greedy search must use num_beams=1!'
                generate_args.update(do_sample=False, num_beams=args.num_beams)
            elif args.sampling == 'beam_search':
                generate_args.update(do_sample=False, num_beams=args.num_beams)
            
            # 生成输出
            outputs = model.generate(**generate_args)
        
        # 处理输出
        decoded_outputs = tokenizer.decode(outputs[0][input_ids.input_ids.size(1):].cpu(), skip_special_tokens=True).strip()
        
        # 保存结果
        img_save["caption"] = decoded_outputs
        ans_file.write(json.dumps(img_save) + "\n")
        ans_file.flush()
    
    ans_file.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 基础参数
    parser.add_argument("--model-path", type=str, default="/mnt/workspace/ckpt/Qwen-VL")
    parser.add_argument("--image-folder", type=str, default="../../Dataset/Coco/val2014")
    parser.add_argument("--answers-file", type=str, default="answer.jsonl")
    parser.add_argument("--conv-mode", type=str, default="llava_v1")
    
    # 生成参数
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=1)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--sampling", type=str, default='sample')
    parser.add_argument("--num_beams", type=int, default=1)
    
    # SCATR参数
    parser.add_argument("--use_semantic", action='store_true', default=False)
    parser.add_argument("--attention_weight_a1", type=float, default=15.0)
    parser.add_argument("--attention_weight_a2", type=float, default=0.1)
    
    # Clearsight参数
    parser.add_argument("--use_clearsight", action='store_true', default=False)
    
    # 随机种子
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    set_seed(args.seed)
    eval_model(args)
