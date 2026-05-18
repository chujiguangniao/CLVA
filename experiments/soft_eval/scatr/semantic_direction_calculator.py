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

def apply_attention_weighting(attention_weights, image_token_start, image_token_end, A, B, sensitive_mask=None, non_sensitive_mask=None, a1=1.5, a2=0.5, w1=0.8, layer_idx=13):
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
        weighting_mask[non_sensitive_mask_expanded] = 0  # 减弱非敏感区域
        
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
            'attention_weight_a1': 0.4,
            'attention_weight_a2': 0.3,
            'attention_weight_w1': 0.3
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
                                gamma=0.2, low_angle=False, accel=True,
                                input_ids=None, labels=None, images=None, inputs_embeds=None,
                                output_hidden_states=None, return_dict=None, modi_mask=False,
                                use_mask=False, mask_mode="", images_cd=None, cd_beta=None, cd_alpha=None):
        # 强制输出注意力权重
        force_output_attentions = True
        # 调用原始forward，获取注意力输出、权重和past_key_value（包含value_states）
        if past_key_value_without_pos is not None:
            attn_output, attn_weights, past_key_value = self.original_forward(
                hidden_states, attention_mask, position_ids, past_key_value, 
                past_key_value_without_pos, force_output_attentions, use_cache, 
                adaptive_mask, key_pos, modi_pos, past_attns, layer_idx, gamma, low_angle, accel
            )
        else:
            attn_output, attn_weights, past_key_value = self.original_forward(
                hidden_states, attention_mask, position_ids, past_key_value, 
                None, force_output_attentions, use_cache, 
                adaptive_mask, key_pos, modi_pos, past_attns, layer_idx, gamma, low_angle, accel
            )
        
        # 定位图像token和文本token位置
        if key_pos is None or len(key_pos) == 0:
            if input_ids is not None:
                image_token_indices = torch.where(input_ids[0] == IMAGE_TOKEN_INDEX)[0]
                if len(image_token_indices) > 0:
                    image_token_start = image_token_indices.min().item()
                    image_token_end = image_token_indices.max().item()
                    key_pos = [{"image_token_start": image_token_start, "image_token_end": image_token_end}]
                else:
                    return attn_output, attn_weights, past_key_value
            else:
                return attn_output, attn_weights, past_key_value
        
        try:
            image_token_start = key_pos[0]['image_token_start']
            image_token_end = key_pos[0]['image_token_end'] -1

            attn_weights = F.softmax(attn_weights, dim=-1)

            # 13层存储非敏感头均值A和非敏感区域掩码
            if layer_idx == 1:
                _, A, _, non_sensitive_mask = calculate_head_attention_averages(attn_weights, image_token_start, image_token_end)
                model.layer_attention_info['A'] = A  # [bsz, IMG_LEN]
                model.layer_attention_info['non_sensitive_mask'] = non_sensitive_mask  # [bsz, IMG_LEN]
            
            # 15层存储敏感头均值B和敏感区域掩码
            elif layer_idx == 14:
                B, _, sensitive_mask, _ = calculate_head_attention_averages(attn_weights, image_token_start, image_token_end)
                model.layer_attention_info['B'] = B  # [bsz, IMG_LEN]
                model.layer_attention_info['sensitive_mask'] = sensitive_mask  # [bsz, IMG_LEN]

            # 16层及以后校正注意力权重（核心修复：不再重复计算q/k/v，直接修正权重后复用原始输出逻辑）
            elif layer_idx > 14  and 'A' in model.layer_attention_info and 'B' in model.layer_attention_info:
                A = model.layer_attention_info['A']
                B = model.layer_attention_info['B']
                
                # 获取敏感区域和非敏感区域掩码
                sensitive_mask = model.layer_attention_info.get('sensitive_mask')
                non_sensitive_mask = model.layer_attention_info.get('non_sensitive_mask')
                
                # 对视觉敏感区域和非敏感区域进行差异化加权调整
                adjusted_weights = apply_attention_weighting(
                    attn_weights,
                    image_token_start,
                    image_token_end,
                    A,
                    B,
                    sensitive_mask=sensitive_mask,
                    non_sensitive_mask=non_sensitive_mask,
                    a1=model.scatr_config['attention_weight_a1'],  # 增强敏感区域的系数
                    a2=model.scatr_config['attention_weight_a2'],  # 减弱非敏感区域的系数
                    w1=model.scatr_config['attention_weight_w1'],  # 原始注意力的保留比例
                    layer_idx=layer_idx
                )
                
                # 复用原始value_states（从past_key_value中获取，避免重复投影）
                # past_key_value[1]是当前层的value_states，形状：[bsz, num_kv_heads, seq_len, head_dim]
                value_states = past_key_value[1] if past_key_value is not None else None
                if value_states is None:
                    # 若没有past_key_value，从原始hidden_states重新计算value_states（仅一次）
                    if self.pretraining_tp > 1:
                        value_slices = self.v_proj.weight.split((self.num_key_value_heads * self.head_dim) // self.pretraining_tp, dim=0)
                        value_states = torch.cat([F.linear(hidden_states, value_slices[i]) for i in range(self.pretraining_tp)], dim=-1)
                    else:
                        value_states = self.v_proj(hidden_states)
                    value_states = value_states.view(hidden_states.shape[0], hidden_states.shape[1], self.num_key_value_heads, self.head_dim).transpose(1, 2)
                    value_states = self._repeat_kv(value_states, self.num_key_value_groups)
                
                # 用修正后的权重重新计算注意力输出（仅这一步是新的，复用value_states）
                bsz, num_heads, q_len, _ = adjusted_weights.shape
                new_attn_output = torch.matmul(adjusted_weights, value_states)  # [bsz, num_heads, q_len, head_dim]
                
                new_attn_output = new_attn_output.transpose(1, 2).contiguous().view(bsz, q_len, -1)  # [bsz, q_len, hidden_size]
                
                # 应用输出投影（复用原始o_proj）
                if self.pretraining_tp > 1:
                    output_slices = self.o_proj.weight.split(new_attn_output.shape[-1] // self.pretraining_tp, dim=1)
                    new_attn_output = torch.cat([F.linear(new_attn_output[..., i*output_slices[0].size(1):(i+1)*output_slices[0].size(1)], output_slices[i]) for i in range(self.pretraining_tp)], dim=-1)
                else:
                    new_attn_output = self.o_proj(new_attn_output)
                
                # 保存16层及以后的加权前注意力权重，用于可视化
                # if layer_idx >= 15:
                #     # 存储最后一个token对视觉token的注意力（加权前）
                #     if not hasattr(model, 'last_token_visual_attentions_before_weight'):
                #         model.last_token_visual_attentions_before_weight = []
                #     # 提取最后一个查询token对所有视觉token的注意力（加权前）
                #     last_token_attn_before = attn_weights[0, :, -1, image_token_start:image_token_end+1].detach().cpu().numpy()
                #     model.last_token_visual_attentions_before_weight.append({
                #         'layer_idx': layer_idx,
                #         'attentions': last_token_attn_before,
                #         'image_token_start': image_token_start,
                #         'image_token_end': image_token_end
                #     })
                
                # 更新注意力输出（不再重复计算q/k/v，修复冗余问题）
                attn_output = new_attn_output
                attn_weights = adjusted_weights
                
            # 保存16层及以后的加权后注意力权重，用于可视化
            # if layer_idx >= 1:
            #     # 存储最后一个token对视觉token的注意力
            #     if not hasattr(model, 'last_token_visual_attentions'):
            #         model.last_token_visual_attentions = []
            #     # 提取最后一个查询token对所有视觉token的注意力
            #     last_token_attn = attn_weights[0, :, -1, image_token_start:image_token_end+1].detach().cpu().numpy()
            #     model.last_token_visual_attentions.append({
            #         'layer_idx': layer_idx,
            #         'attentions': last_token_attn,
            #         'image_token_start': image_token_start,
            #         'image_token_end': image_token_end
            #     })
                
        except Exception as e:
            print(f"Error in SCATR attention modulation for layer {layer_idx}: {e}")
        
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


def apply_scatr_to_model(model, attention_weight_a1=0.5, attention_weight_a2=0.7, attention_weight_w1=0.3):
    config = {
        'attention_weight_a1': attention_weight_a1,
        'attention_weight_a2': attention_weight_a2,
        'attention_weight_w1': attention_weight_w1
    }
    return integrate_scatr_with_model(model, config)



def visualize_attention_heatmap(model, image_path, output_path, use_weighted=True, image_processor=None):
    """
    可视化最后一个token对视觉的注意力热力图
    仅使用16层及以后的注意力权重，并将每层单独的热力图合并到一个大图中
    
    Args:
        model: 模型对象，包含注意力权重属性
        image_path: 原始图像路径
        output_path: 热力图输出路径
        use_weighted: 是否使用加权后的注意力权重，False表示使用加权前的权重
        image_processor: 图像处理器，用于获取正确的预处理尺寸
    """
    # 根据参数选择要使用的注意力权重属性
    attention_attr_name = 'last_token_visual_attentions' if use_weighted else 'last_token_visual_attentions_before_weight'
    
    if not hasattr(model, attention_attr_name) or len(getattr(model, attention_attr_name)) == 0:
        print(f"没有可用的{'加权后' if use_weighted else '加权前'}注意力权重数据用于可视化")
        return
    
    try:
        import math
        
        # 加载原始图像
        img = cv2.imread(image_path)
        if img is None:
            print(f"无法加载图像: {image_path}")
            return
        original_height, original_width = img.shape[:2]
        
        # 收集16层及以后的每一层注意力数据
        layer_attentions = {}
        for layer_data in getattr(model, attention_attr_name):
            if layer_data['layer_idx'] >= 1:
                # 对于每一层，计算该层内所有头的平均注意力
                layer_avg_attn = np.mean(layer_data['attentions'], axis=0)
                layer_attentions[layer_data['layer_idx']] = layer_avg_attn
        
        if not layer_attentions:
            print("没有找到16层及以后的注意力数据")
            return
        
        # 确保目录存在
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        
        # 获取层数并计算布局
        layers = sorted(layer_attentions.keys())
        num_layers = len(layers)
        max_layers_per_row = 4  # 每行最多显示的层数
        rows = (num_layers + max_layers_per_row - 1) // max_layers_per_row  # 向上取整计算行数
        cols = min(num_layers, max_layers_per_row)
        
        # 创建大图像用于放置所有层的热图
        plt.figure(figsize=(cols * 6, rows * 6))
        
        # 处理每一层的注意力热图
        for i, layer_idx in enumerate(layers):
            # 创建子图
            plt.subplot(rows, cols, i + 1)
            
            # 获取该层的注意力向量
            attn_vec = layer_attentions[layer_idx]
            
            # 使用与single_result_map.py相同的网格计算逻辑
            L = attn_vec.shape[0]
            # 更智能的网格计算
            s = int(math.sqrt(L))
            if s * s == L:
                grid_h = grid_w = s
            else:
                # fallback到最接近的因子
                grid_h = int(math.floor(math.sqrt(L)))
                grid_w = int(math.ceil(L / grid_h))
                # 计算需要填充的大小
                pad = grid_h * grid_w - L
                if pad > 0:
                    attn_vec = np.concatenate([attn_vec, np.zeros(pad, dtype=attn_vec.dtype)])
            
            # 重塑为网格
            attn_map = attn_vec.reshape(grid_h, grid_w)
            
            # 归一化注意力权重
            if attn_map.max() > attn_map.min():
                attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min())
            
            # 使用与single_result_map.py相同的预处理尺寸逻辑
            # 自动读取vision tower的实际输入分辨率
            try:
                if image_processor is not None:
                    vision_h = image_processor.crop_size['height']
                    vision_w = image_processor.crop_size['width']
                else:
                    vision_h = vision_w = 448  # fallback when no image_processor
            except:
                vision_h = vision_w = 448  # fallback when access fails
            preprocessed_size = (vision_h, vision_w)
            
            # 确保attn_map是float32数组
            attn_map_float = np.array(attn_map, dtype=np.float32)
            
            # 先调整到预处理图像大小
            resized_to_preprocessed = cv2.resize(attn_map_float, preprocessed_size, interpolation=cv2.INTER_LINEAR)
            
            # Step 2: 再调整到原始图像大小
            heatmap = cv2.resize(resized_to_preprocessed, (original_width, original_height), interpolation=cv2.INTER_LINEAR)
            
            # 创建热力图并应用颜色映射
            heatmap_colored = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
            
            # 叠加热力图到原始图像
            overlay = cv2.addWeighted(img, 0.6, heatmap_colored, 0.4, 0)
            
            # 转换BGR到RGB以用于matplotlib
            overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
            
            # 在子图中显示图像
            plt.imshow(overlay_rgb)
            plt.title(f'Layer {layer_idx}', fontsize=10)
            plt.axis('off')
    
        # 调整布局并保存
        plt.tight_layout()
        plt.savefig(output_path, bbox_inches='tight', pad_inches=0.2)
        plt.close()
        
        print(f"所有层{'加权后' if use_weighted else '加权前'}注意力热力图已保存到: {output_path}")
        
    except Exception as e:
        print(f"可视化{'加权后' if use_weighted else '加权前'}热力图时出错: {e}")
        import traceback
        traceback.print_exc()
