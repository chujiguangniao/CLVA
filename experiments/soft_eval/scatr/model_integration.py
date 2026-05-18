import torch
import torch.nn as nn
import types
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
from llava.constants import IMAGE_TOKEN_INDEX

# 写死的系统参数
SYS_LEN = 35  # 系统提示token数量
IMG_LEN = 576  # 图像token数量


def calculate_head_attention_averages(attention_weights, image_token_start, image_token_end):
    """
    计算视觉敏感头和非视觉敏感头的注意力平均值，以及前10%视觉注意力区域的掩码
    
    Args:
        attention_weights: 原始注意力权重张量，形状为 [batch_size, num_heads, seq_len_q, seq_len_k]
        image_token_start: 图像token的起始位置
        image_token_end: 图像token的结束位置
        
    Returns:
        sensitive_head_avg: 视觉敏感头的平均注意力
        non_sensitive_head_avg: 非视觉敏感头的平均注意力
        sensitive_region_mask: 敏感头前10%注意力区域的掩码
        non_sensitive_region_mask: 非敏感头前10%注意力区域的掩码
    """
    batch_size, num_heads, seq_len_q, seq_len_k = attention_weights.shape
    
    # 确定文本token的起始位置
    text_start_pos = image_token_end + 1
    
    # 提取文本token对视觉token的注意力权重
    text_to_image_attn = attention_weights[:, :, text_start_pos:, image_token_start:image_token_end+1]
    
    # 计算每个head的视觉关注量
    # 对于每个head，计算其对所有视觉token的平均关注度
    head_visual_attention = text_to_image_attn.mean(dim=(2, 3))  # [batch_size, num_heads]
    
    # 筛选视觉敏感head集合：使用均值+标准差作为阈值
    mean_attention = head_visual_attention.mean(dim=1, keepdim=True)
    std_attention = head_visual_attention.std(dim=1, keepdim=True)
    threshold = mean_attention + 1 * std_attention  # 使用λ_vis=1.0
    threshold1 = mean_attention - 1 * std_attention
    
    # 创建视觉敏感head的掩码
    sensitive_head_mask = head_visual_attention > threshold  # [batch_size, num_heads]
    
    # 创建非视觉敏感head的掩码（取反）
    non_sensitive_head_mask = head_visual_attention < threshold1 # [batch_size, num_heads]
    
    # 提取所有文本token对视觉token的注意力
    text_to_image_attn = attention_weights[:, :, text_start_pos:, image_token_start:image_token_end+1]
    # 提取最后一个文本token对视觉token的注意力
    last_token_to_image_attn = attention_weights[:, :, -1, image_token_start:image_token_end+1]
    
    # 对每个样本处理
    sensitive_head_avg_list = []
    non_sensitive_head_avg_list = []
    sensitive_region_mask_list = []
    non_sensitive_region_mask_list = []
    
    for i in range(batch_size):
        # 计算视觉敏感头的平均注意力
        if sensitive_head_mask[i].any():
            # 仅使用敏感head的注意力
            sensitive_attn = last_token_to_image_attn[i, sensitive_head_mask[i], :]
            # 对选中的head取平均
            sensitive_avg_attn = sensitive_attn.mean(dim=0)
            
            # 使用Z-score方法检测离群值作为敏感区域掩码
            mean_val = sensitive_avg_attn.mean()
            std_val = sensitive_avg_attn.std()
            # 设置Z-score阈值，只选择明显大于均值的值作为离群值
            z_score_threshold = 2  # 可以根据需要调整阈值
            # 计算Z-score并找出离群值
            z_scores = (sensitive_avg_attn - mean_val) / (std_val + 1e-8)  # 添加小量避免除零
            sensitive_region_mask = z_scores > z_score_threshold

            
            # 如果没有检测到离群值，至少选择最大值作为敏感区域
            if not sensitive_region_mask.any() and sensitive_avg_attn.numel() > 0:
                max_idx = sensitive_avg_attn.argmax()
                sensitive_region_mask[max_idx] = True
        else:
            # 如果没有敏感head，使用零向量和空掩码
            sensitive_avg_attn = torch.zeros_like(last_token_to_image_attn[i, 0])
            sensitive_region_mask = torch.zeros_like(last_token_to_image_attn[i, 0]).bool()
        
        # 计算非视觉敏感头的平均注意力
        if non_sensitive_head_mask[i].any():
            # 仅使用非敏感head的注意力
            non_sensitive_attn = last_token_to_image_attn[i, non_sensitive_head_mask[i], :]
            # 对选中的head取平均
            non_sensitive_avg_attn = non_sensitive_attn.mean(dim=0)
            
            # 使用Z-score方法检测离群值作为非敏感区域掩码
            mean_val = non_sensitive_avg_attn.mean()
            std_val = non_sensitive_avg_attn.std()
            # 设置Z-score阈值，只选择明显大于均值的值作为离群值
            z_score_threshold = 2  # 可以根据需要调整阈值
            # 计算Z-score并找出离群值
            z_scores = (non_sensitive_avg_attn - mean_val) / (std_val + 1e-8)  # 添加小量避免除零
            non_sensitive_region_mask = z_scores > z_score_threshold

            # 如果没有检测到离群值，至少选择最大值作为非敏感区域
            if not non_sensitive_region_mask.any() and non_sensitive_avg_attn.numel() > 0:
                max_idx = non_sensitive_avg_attn.argmax()
                non_sensitive_region_mask[max_idx] = True
        else:
            # 如果没有非敏感head，使用零向量和空掩码
            non_sensitive_avg_attn = torch.zeros_like(last_token_to_image_attn[i, 0])
            non_sensitive_region_mask = torch.zeros_like(last_token_to_image_attn[i, 0]).bool()

        # 添加到列表
        sensitive_head_avg_list.append(sensitive_avg_attn)
        non_sensitive_head_avg_list.append(non_sensitive_avg_attn)
        sensitive_region_mask_list.append(sensitive_region_mask)
        non_sensitive_region_mask_list.append(non_sensitive_region_mask)
        
    # 堆叠所有样本的结果
    sensitive_head_avg = torch.stack(sensitive_head_avg_list, dim=0)
    non_sensitive_head_avg = torch.stack(non_sensitive_head_avg_list, dim=0)
    sensitive_region_mask = torch.stack(sensitive_region_mask_list, dim=0)
    non_sensitive_region_mask = torch.stack(non_sensitive_region_mask_list, dim=0)
    
    return sensitive_head_avg, non_sensitive_head_avg, sensitive_region_mask, non_sensitive_region_mask

def apply_attention_weighting(attention_weights, image_token_start, image_token_end, A, B, sensitive_mask=None, non_sensitive_mask=None, a1=1.5, a2=0.5, layer_idx=13):
    """
    应用注意力权重调整到文本对视觉token的注意力分布，对敏感区域和非敏感区域进行差异化加权
    
    Args:
        attention_weights: 原始注意力权重张量，形状为 [batch_size, num_heads, seq_len_q, seq_len_k]
        image_token_start: 图像token的起始位置
        image_token_end: 图像token的结束位置
        A: 非视觉敏感头对视觉的注意力均值
        B: 视觉敏感头对视觉的注意力均值
        sensitive_mask: 敏感头前10%注意力区域的掩码
        non_sensitive_mask: 非敏感头前10%注意力区域的掩码
        a1: 敏感区域增强系数
        a2: 非敏感区域减弱系数
        w1: 原始注意力权重的保留比例
        layer_idx: 当前层索引
    
    Returns:
        调整后的注意力权重张量
    """
    # 确定文本token的起始位置
    text_start_pos = image_token_end + 1
    
    # 提取文本token对视觉token的注意力权重
    text_to_image_attn = attention_weights[:, :, text_start_pos:, image_token_start:image_token_end+1]
    
    # 检查是否存在NaN值
    if torch.isnan(text_to_image_attn).any():
        print(f"Warning: NaN detected in text_to_image_attn at layer {layer_idx}, skipping weighting")
        return attention_weights
    
    # 如果提供了敏感区域和非敏感区域掩码，使用它们进行差异化加权
    if sensitive_mask is not None and non_sensitive_mask is not None:
        # 为每个头和查询token扩展掩码维度
        batch_size = text_to_image_attn.shape[0]
        num_heads = text_to_image_attn.shape[1]
        num_query_tokens = text_to_image_attn.shape[2]
        
        # 扩展掩码维度以匹配text_to_image_attn的形状
        sensitive_mask_expanded = sensitive_mask.unsqueeze(1).unsqueeze(1).expand(batch_size, num_heads, num_query_tokens, -1)
        non_sensitive_mask_expanded = non_sensitive_mask.unsqueeze(1).unsqueeze(1).expand(batch_size, num_heads, num_query_tokens, -1)
        
        # 创建加权掩码：对敏感区域使用a1，对非敏感区域使用a2
        weighting_mask = torch.ones_like(text_to_image_attn)
        weighting_mask[sensitive_mask_expanded] = 15  # 增强敏感区域
        weighting_mask[non_sensitive_mask_expanded] = 0.1  # 减弱非敏感区域
        
        # 应用加权掩码
        adjusted_attn = text_to_image_attn * weighting_mask
    else:
        # 如果没有掩码，使用默认的加权方式
        adjusted_attn = text_to_image_attn
    
    # 将调整后的注意力权重放回原始张量中
    attention_weights[:, :, text_start_pos:, image_token_start:image_token_end+1] = adjusted_attn
                
    # 对整个序列重新归一化
    attention_weights = F.relu(attention_weights)
    attention_weights = attention_weights / (attention_weights.sum(dim=-1, keepdim=True))
    
    return attention_weights

def integrate_scatr_with_model(model, config=None):
    if config is None:
        config = {
            'attention_weight_a1': 15,
            'attention_weight_a2': 0.1,
        }
    
    model.scatr_config = config
    model.scatr_enabled = True
    model.layer_attention_info = {}  # 存储A和B
    
    # 保存原始forward方法
    # original_forward = model.model.layers[0].self_attn.forward
    
    def custom_attention_forward(self, hidden_states, attention_mask=None, position_ids=None, 
                             past_key_value=None, past_key_value_without_pos=None, 
                             output_attentions=False, use_cache=False, adaptive_mask=False, 
                             key_pos=None, modi_pos=False, past_attns=None, layer_idx=-1, 
                             **kwargs):
        # 1. 正常执行原始推理获取权重
        force_output_attentions = True
        attn_output, attn_weights, past_key_value = self.original_forward(
            hidden_states, attention_mask, position_ids, past_key_value, 
            past_key_value_without_pos, force_output_attentions, use_cache, 
            adaptive_mask, key_pos, modi_pos, past_attns, layer_idx, **kwargs
        )

        # 2. 获取/维护图像位置 (关键：解决解码阶段找不到索引的问题)
        q_len = hidden_states.shape[1]
        is_prefill = q_len > 1  # 简单判断是否为 Prefill 阶段

        if is_prefill:
            # Prefill 阶段：根据 input_ids 定位并存入模型属性中
            input_ids = kwargs.get('input_ids', None)
            if input_ids is not None:
                image_token_indices = torch.where(input_ids[0] == IMAGE_TOKEN_INDEX)[0]
                if len(image_token_indices) > 0:
                    self.img_start = image_token_indices.min().item()
                    self.img_end = image_token_indices.max().item()
        
        # 如果没存过索引，说明还没到图像或逻辑不对，直接跳过
        if not hasattr(self, 'img_start'):
            return attn_output, attn_weights, past_key_value

        try:
            # 3. 计算与校正逻辑
            total_layers = len(model.model.layers)
            mid_layer = total_layers // 2
            
            # 将注意力转换回概率空间进行分析（如果是 Logits 的话）
            # 注意：有些模型 original_forward 返回的是 Softmax 后的，有些不是，这里假设需要 Softmax
            # attn_weights_prob = F.softmax(attn_weights, dim=-1) 

            # --- 第一步：获取 Dual Anchor ---
            if layer_idx == 1:
                _, A, _, non_sensitive_mask = calculate_head_attention_averages(attn_weights, self.img_start, self.img_end)
                # 持久化存储，供 Decoding 阶段使用
                model.layer_attention_info['A'] = A 
                model.layer_attention_info['non_sensitive_mask'] = non_sensitive_mask
            
            elif layer_idx == mid_layer - 2:
                B, _, sensitive_mask, _ = calculate_head_attention_averages(attn_weights, self.img_start, self.img_end)
                model.layer_attention_info['B'] = B
                model.layer_attention_info['sensitive_mask'] = sensitive_mask

            # --- 第二步：在深层应用校正 (此时 Prefill 和 Decoding 都会进入这里) ---
            elif layer_idx > mid_layer - 2 and layer_idx < total_layers - 1 and 'A' in model.layer_attention_info and 'B' in model.layer_attention_info:
                A = model.layer_attention_info['A']
                B = model.layer_attention_info['B']
                s_mask = model.layer_attention_info['sensitive_mask']
                ns_mask = model.layer_attention_info['non_sensitive_mask']

                # 注意：Decoding 阶段 text_start_pos 逻辑需要调整
                # 在 Decoding 阶段，当前的 query 本身就是 text，所以 text_start_pos 就是 0
                curr_text_start = self.img_end + 1 if is_prefill else 0
                
                # 对当前 Query 进行校正
                # 我们需要重写一个适配 Decoding 的 apply 逻辑或调整原函数
                adjusted_weights = apply_attention_weighting_persistent(
                    attn_weights, self.img_start, self.img_end,
                    s_mask, ns_mask,
                    a1=model.scatr_config['attention_weight_a1'],
                    a2=model.scatr_config['attention_weight_a2'],
                    is_prefill=is_prefill
                )

                # 4. 重新计算输出
                # 复用 Value states (从 past_key_value[1] 获取)
                value_states = past_key_value[1] 
                # 重新计算投影... (保持你之前的 new_attn_output 计算逻辑)
                # ...
                attn_output = new_attn_output
                attn_weights = adjusted_weights

        except Exception as e:
            print(f"Error: {e}")

        return attn_output, attn_weights, past_key_value
    
    # 辅助函数：重复kv头以匹配query头数量
    def _repeat_kv(self, key_value, num_key_value_groups):
        bsz, num_key_value_heads, seq_len, head_dim = key_value.shape
        key_value = key_value[:, :, None, :, :].expand(bsz, num_key_value_heads, num_key_value_groups, seq_len, head_dim)
        return key_value.reshape(bsz, num_key_value_heads * num_key_value_groups, seq_len, head_dim)
    
    # 替换所有层的forward方法
    for layer in model.model.layers:
        layer.self_attn.original_forward = layer.self_attn.forward
        layer.self_attn.forward = types.MethodType(custom_attention_forward, layer.self_attn)
        if not hasattr(layer.self_attn, '_repeat_kv'):
            layer.self_attn._repeat_kv = types.MethodType(_repeat_kv, layer.self_attn)
    
    return model


def apply_scatr_to_model(model, attention_weight_a1=15, attention_weight_a2=0.1):
    config = {
        'attention_weight_a1': attention_weight_a1,
        'attention_weight_a2': attention_weight_a2,
    }
    return integrate_scatr_with_model(model, config)


