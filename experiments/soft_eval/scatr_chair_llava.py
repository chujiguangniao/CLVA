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

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, get_model_name_from_path, KeywordsStoppingCriteria, process_images
from torch.cuda.amp import autocast
from PIL import Image
import math
from transformers import set_seed
from scatr.model_integration import apply_scatr_to_model  # 导入SCATR注意力机制
from clearsight.model_integration_llava_clearsight import apply_clearsight_to_model  # 导入Clearsight方法

def eval_model(args):
    # 模型加载
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(model_path, args.model_base, model_name)
    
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
        image = Image.open(image_path).convert('RGB')    
        
        # CPU 上处理图像，节省 GPU 显存
        image_tensor = image_processor.preprocess(image, return_tensors='pt')['pixel_values'][0]
        
        image_tensor = image_tensor.unsqueeze(0).half() #不转cuda
        
        # 设置问题
        qs = "Please describe this image in detail."
        cur_prompt = qs

        # 构建提示
        if model.config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs
        else:
            qs = DEFAULT_IMAGE_TOKEN + '\n' + qs
            
        # 构建对话
        conv = conv_templates[args.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        # 处理输入
        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
        _, image_token_indices = torch.where(input_ids  == IMAGE_TOKEN_INDEX)
        len_input_ids = input_ids.shape[1]
        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        keywords = [stop_str]
        stopping_criteria = KeywordsStoppingCriteria(keywords, tokenizer, input_ids)
        
        # 设置key_pos
        key_pos = [{"image_token_start": image_token_indices,  "image_token_end": image_token_indices + 1 - len_input_ids}]
        
        # 生成参数
        generate_args = dict(
            inputs=input_ids,
            images=image_tensor.cuda(),
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_new_tokens=128,
            use_cache=True,
            key_pos=key_pos,
            stopping_criteria=[stopping_criteria],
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
        with torch.inference_mode(), autocast():
            output_ids = model.generate(**generate_args)
        
        # 处理输出
        input_token_len = input_ids.shape[1]
        n_diff_input_output = (input_ids != output_ids[:, :input_token_len]).sum().item()
        if n_diff_input_output > 0:
            print(f'[Warning] {n_diff_input_output} output_ids are not the same as the input_ids')
        outputs = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0]
        outputs = outputs.strip()
        if outputs.endswith(stop_str):
            outputs = outputs[:-len(stop_str)]
        
        # 保存结果
        img_save["caption"] = outputs
        ans_file.write(json.dumps(img_save)+ "\n")
        ans_file.flush()
    
    ans_file.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="facebook/opt-350m")
    parser.add_argument("--model-base", type=str, default=None)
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
    
    # Clearsight相关参数
    parser.add_argument("--use_clearsight", action='store_true', default=False, help="启用Clearsight")
    
    args = parser.parse_args()
    set_seed(args.seed)
    eval_model(args)