import argparse
import torch
import os
import json
from tqdm import tqdm
import shortuuid
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, get_model_name_from_path, KeywordsStoppingCriteria
from PIL import Image
import math
from torch.cuda.amp import autocast
from transformers import set_seed
from lavis.models import load_model_and_preprocess

# 导入SCATR注意力机制
from scatr.model_integration_instructblip import apply_scatr_to_model
from clearsight.model_integration_blip_clearsight import apply_clearsight_to_model

def split_list(lst, n):
    """Split a list into n (roughly) equal-sized chunks"""
    chunk_size = math.ceil(len(lst) / n)  # integer division
    return [lst[i:i+chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]


def eval_model(args):
    # 模型加载
    disable_torch_init()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = os.path.expanduser(args.model_path)
    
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
        print("已应用SCATR注意力机制到InstructBLIP模型")
    

    
    # 加载问题文件
    questions = [json.loads(q) for q in open(os.path.expanduser(args.question_file), "r")]
    
    # 设置输出文件
    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)
    ans_file = open(answers_file, "w")
    
    # 处理每个问题
    for line in tqdm(questions):
        idx = line["question_id"]
        image_file = line["image"]
        qs = line["text"]
        prompt = qs + " Please answer this question with one word."

        # 加载并处理图像
        raw_image = Image.open(os.path.join(args.image_folder, image_file)).convert("RGB")
        image_tensor = vis_processors["eval"](raw_image).unsqueeze(0).to(device)
        
        # 生成参数
        with torch.inference_mode(), autocast():
            generate_args = dict(
                samples={"image": image_tensor, "prompt": prompt},
                num_beams=1,
                top_p=args.top_p,
                repetition_penalty=1,
                temperature=args.temperature,
            )
            
            # 根据采样策略设置参数
            if args.sampling == 'sample':
                generate_args.update(use_nucleus_sampling=True)
            elif args.sampling == 'greedy_search':
                assert args.num_beams == 1, 'greedy search must use num_beams=1!'
                generate_args.update(use_nucleus_sampling=False, num_beams=args.num_beams)
            elif args.sampling == 'beam_search':
                generate_args.update(use_nucleus_sampling=False, num_beams=args.num_beams)
        
        # 生成回答
        outputs = model.generate(**generate_args)
        outputs = outputs[0]
        
        # 保存结果
        ans_file.write(json.dumps({
            "question_id": idx,
            "prompt": prompt,
            "text": outputs,
            "model_id": "instruct_blip_scatr",
            "image": image_file,
            "metadata": {}
        }) + "\n")
        ans_file.flush()
    
    ans_file.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--model-path", type=str, default="facebook/opt-350m")
    parser.add_argument("--image-folder", type=str, default="")
    parser.add_argument("--question-file", type=str, default="tables/question.jsonl")
    parser.add_argument("--answers-file", type=str, default="answer.jsonl")
    parser.add_argument("--conv-mode", type=str, default="llava_v1")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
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
