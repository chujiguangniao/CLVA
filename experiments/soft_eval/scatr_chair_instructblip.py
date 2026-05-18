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
from torch.cuda.amp import autocast
from transformers import set_seed
from lavis.models import load_model_and_preprocess
from scatr.model_integration_instructblip import apply_scatr_to_model  # 导入SCATR注意力机制
from clearsight.model_integration_blip_clearsight import apply_clearsight_to_model  # 导入Clearsight注意力机制



def eval_model(args):
    # 模型加载
    disable_torch_init()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载InstructBLIP模型
    model, vis_processors, _ = load_model_and_preprocess(
        name="blip2_vicuna_instruct", 
        model_type="vicuna7b", 
        is_eval=True, 
        device=device
    )
    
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
    
    # 设置输出文件
    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)
    ans_file = open(answers_file, "w")
    
    # 处理图像
    for img_id in tqdm(range(500)):
        if img_id == 500:
            break
        img_file = img_files[img_id]
        img_id = int(img_file.split(".jpg")[0][-6:])
        img_info = img_dict[img_id]     
        assert img_info["name"] == img_file
        img_anns = set(img_info["anns"])
        img_save = {}
        img_save["image_id"] = img_id
        image_path = os.path.join(args.image_folder, img_file)
        
        # 加载并处理图像
        raw_image = Image.open(image_path).convert("RGB")
        image_tensor = vis_processors["eval"](raw_image).unsqueeze(0).to(device)
        
        # 设置问题
        qs = "Please describe this image in detail."
        cur_prompt = qs
        
        # 构建提示
        prompt = qs
        
        # 生成参数
        generate_args = dict(
            samples={"image": image_tensor, "prompt": prompt},
            num_beams=args.num_beams,
            top_p=args.top_p,
            repetition_penalty=1,
            temperature=args.temperature,
        )

        # 根据采样策略设置参数
        if args.sampling == 'sample':
            generate_args.update(use_nucleus_sampling=True)
        elif args.sampling == 'greedy_search':
            assert args.num_beams == 1, 'greedy search must use num_beams=1!'
            generate_args.update(use_nucleus_sampling=False)
        elif args.sampling == 'beam_search':
            generate_args.update(use_nucleus_sampling=False)

        # 生成输出
        with torch.inference_mode(), autocast():
            outputs = model.generate(**generate_args)
            outputs = outputs[0]
        
        # 处理输出
        decoded_outputs = outputs.strip()
        
        # 保存结果
        img_save["caption"] = decoded_outputs
        ans_file.write(json.dumps(img_save)+ "\n")
        ans_file.flush()
    
    ans_file.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="Salesforce/instructblip-vicuna-7b")
    parser.add_argument("--image-folder", type=str, default="")
    parser.add_argument("--answers-file", type=str, default="answer.jsonl")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=1)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampling", type=str, default='sample')
    parser.add_argument("--num_beams", type=int, default=1)
    
    # SCATR注意力机制相关参数
    parser.add_argument("--use_semantic", action='store_true', default=False, help="启用SCATR注意力加权方案")
    parser.add_argument("--attention_weight_a1", type=float, default=0.4, help="敏感区域增强系数")
    parser.add_argument("--attention_weight_a2", type=float, default=0.3, help="非敏感区域减弱系数")
    
    # Clearsight参数
    parser.add_argument("--use_clearsight", action='store_true', default=False)
    
    args = parser.parse_args()
    set_seed(args.seed)
    eval_model(args)
