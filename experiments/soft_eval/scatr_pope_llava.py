import torch
import os
import json
from tqdm import tqdm
import shortuuid
import sys
import argparse
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, get_model_name_from_path, KeywordsStoppingCriteria,process_images
from torch.cuda.amp import autocast
from PIL import Image
import math
from transformers import set_seed
from scatr.model_integration import apply_scatr_to_model  # 导入层替换方法函数
from clearsight.model_integration_llava_clearsight import apply_clearsight_to_model  # 导入Clearsight方法
from vcd_utils.vcd_sample import evolve_vcd_sampling

# evolve_vcd_sampling()

def eval_model(args):
    # 模型加载
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(model_path, args.model_base, model_name)
    
    # 应用新机制到模型
    if args.use_semantic:

        # 使用层替换方法应用SCATR注意力机制
        model = apply_scatr_to_model(
            model,
            attention_weight_a1=args.attention_weight_a1,
            attention_weight_a2=args.attention_weight_a2,
        )
        print("已应用SCATR注意力机制（层替换方法）")
    

    
    # 加载问题数据
    questions = [json.loads(q) for q in open(os.path.expanduser(args.question_file), "r")]
    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)
    ans_file = open(answers_file, "w")
    cnt = 0     # 记录已处理的样本

    for line in tqdm(questions):
        idx = line["question_id"]
        image_file = line["image"]
        qs = line["text"]
        label = line['label']
        cur_prompt = qs
        
        # 构建带有图像token的提示
        if model.config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs
        else:
            qs = DEFAULT_IMAGE_TOKEN + '\n' + qs
        
        # 构建对话模板
        conv = conv_templates[args.conv_mode].copy()
        conv.append_message(conv.roles[0], qs + " Please answer this question with one word.")
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        
        # 处理输入，添加图像token
        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
        
        
        
        # CPU 上处理图像，节省 GPU 显存
        # image = Image.open(os.path.join(args.image_folder, image_file)).convert('RGB')
        # image_tensor = process_images([image], image_processor, model.config)[0]
        # image_tensor = image_tensor.unsqueeze(0).half() #不转cuda
        
        #用image_processor编码器
        image = Image.open(os.path.join(args.image_folder, image_file)).convert('RGB')
        image_tensor = image_processor.preprocess(image, return_tensors='pt')['pixel_values'][0]
        image_tensor = image_tensor.unsqueeze(0).half()  # [1, 3, H, W]
        
        # 你原来用的是一个 <image> 占位，但实际展开后是 576 个 token
        # with torch.no_grad():
        #     image_token_indices = (input_ids == IMAGE_TOKEN_INDEX).nonzero(as_tuple=True)[1]
        # if len(image_token_indices) == 0:
        #     raise ValueError("输入中未找到 IMAGE_TOKEN_INDEX")

        # image_token_start = image_token_indices.min().item()
        # image_token_end   = image_token_indices.max().item()   # 真实结束位置

        # # 完全复用你原来的 key_pos 结构（只是修正了计算错误）
        # key_pos = [{
        #     "image_token_start": image_token_start,
        #     "image_token_end": image_token_end
        # }]
        
                #  v
        _, image_token_indices = torch.where(input_ids  == IMAGE_TOKEN_INDEX)
        _, in_indices = torch.where(input_ids  == 297)
        _, a_indices = torch.where(input_ids  == 263)
        _, there_indices = torch.where(input_ids  == 727)
        _, is_indices = torch.where(input_ids == 3624)
        len_input_ids = input_ids.shape[1]
        if a_indices.shape[0] > 1:
            a_indices = a_indices[1]
        else:
            a_indices = there_indices.squeeze()
        key_pos = [{"image_token_start": image_token_indices,  "image_token_end": image_token_indices + 1 - len_input_ids, "key_qusetion_token_end": -15, "a": a_indices + 576 , "in": in_indices +576, "is": is_indices + 576}]
        

        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        stopping_criteria = KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)

        # 生成回答
        with torch.inference_mode():
            generate_args = dict(
                inputs=input_ids,
                images=image_tensor.cuda(),
                temperature=args.temperature,
                top_p=args.top_p,
                max_new_tokens=64,
                use_cache=True,
                key_pos=key_pos,
                sample_id=cnt,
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
            output_ids = model.generate(**generate_args)
            

            # 清理内存
            # del image_tensor
            # torch.cuda.empty_cache()
        
        # 处理输出
        input_token_len = input_ids.shape[1]
        n_diff_input_output = (input_ids != output_ids[:, :input_token_len]).sum().item()
        if n_diff_input_output > 0:
            print(f'[Warning] {n_diff_input_output} output_ids are not the same as the input_ids')
        
        # 解码输出文本
        outputs = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0]
        outputs = outputs.strip()
        if outputs.endswith(stop_str):
            outputs = outputs[:-len(stop_str)]
        outputs = outputs.strip()
        
        # 写入答案文件
        ans_file.write(json.dumps({"question_id": idx,
                                "prompt": cur_prompt,
                                "text": outputs,
                                "model_id": model_name,
                                "image": image_file,
                                "metadata": {}}) + "\n")
        ans_file.flush()
        cnt += 1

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
    
    # 基于GPT指数平滑抑制的Top10候选散度加权方案相关参数
    parser.add_argument("--use_semantic", action='store_true', default=False, help="启用注意力加权方案")
    parser.add_argument("--attention_weight_a1", type=float, default=0.4, help="B值加权系数")
    parser.add_argument("--attention_weight_a2", type=float, default=0.3, help="A值加权系数")

     # Clearsight相关参数
    parser.add_argument("--use_clearsight", action='store_true', default=False, help="启用Clearsight")
    # 其他参数
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampling", type=str, default='sample')
    parser.add_argument("--num_beams", type=int, default=1)
    
    args = parser.parse_args()
    set_seed(args.seed)
    eval_model(args)