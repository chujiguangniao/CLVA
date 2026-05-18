import torch
import torch.nn as nn
import types
import torch.nn.functional as F
import numpy as np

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
    attention_weights = attention_weights / (attention_weights.sum(dim=-1, keepdim=True) + 1e-8)
    
    return attention_weights

def integrate_scatr_with_model(model, config=None):
    if config is None:
        config = {
            'attention_weight_a1': 15.0,  # 敏感区域增强系数
            'attention_weight_a2': 0.1,   # 非敏感区域减弱系数
        }
    
    model.scatr_config = config
    model.scatr_enabled = True
    model.layer_attention_info = {}  # 存储A和B
    
    def custom_cross_attention_forward(self, hidden_states, attention_mask=None, head_mask=None, 
                                      encoder_hidden_states=None, encoder_attention_mask=None, 
                                      past_key_value=None, output_attentions=False):
        # 强制输出注意力权重
        force_output_attentions = True
        # 调用原始forward，获取注意力输出、权重和past_key_value
        outputs = self.original_forward(
            hidden_states, attention_mask, head_mask, encoder_hidden_states, 
            encoder_attention_mask, past_key_value, force_output_attentions
        )
        
        # 解析输出
        if len(outputs) >= 2 and isinstance(outputs[1], torch.Tensor):
            attn_output, attn_weights = outputs[:2]
        else:
            attn_output = outputs[0]
            # 如果没有返回注意力权重，尝试获取保存的注意力
            if hasattr(self, 'attention_map'):
                attn_weights = self.attention_map
            else:
                attn_weights = None
                print(f"Warning: No attention weights available for layer {self.layer_idx}")
                return outputs
        
        try:
            # 对于Q-Former的跨注意力，query是文本，key/value是图像特征
            # query_tokens在前，所以图像token的位置在encoder_hidden_states中
            if encoder_hidden_states is not None:
                batch_size, num_heads, seq_len_q, seq_len_k = attn_weights.shape
                
                # 图像token在encoder_hidden_states中
                image_token_start = 0
                image_token_end = encoder_hidden_states.size(1) - 1
                
                # 设置key_pos
                key_pos = [{"image_token_start": image_token_start, "image_token_end": image_token_end}]
                # print(attn_weights)
                # attn_weights = F.softmax(attn_weights, dim=-1)

                # 第一层存储非敏感头均值A和非敏感区域掩码
                if self.layer_idx == 1:
                    _, A, _, non_sensitive_mask = calculate_head_attention_averages(attn_weights, image_token_start, image_token_end)
                    self.model_ref.layer_attention_info['A'] = A  # [bsz, IMG_LEN]
                    self.model_ref.layer_attention_info['non_sensitive_mask'] = non_sensitive_mask  # [bsz, IMG_LEN]
                
                # 中间层存储敏感头均值B和敏感区域掩码
                elif self.layer_idx == self.model_ref.Qformer.config.num_hidden_layers // 2 - 2:
                    B, _, sensitive_mask, _ = calculate_head_attention_averages(attn_weights, image_token_start, image_token_end)
                    self.model_ref.layer_attention_info['B'] = B  # [bsz, IMG_LEN]
                    self.model_ref.layer_attention_info['sensitive_mask'] = sensitive_mask  # [bsz, IMG_LEN]

                # 最后几层校正注意力权重
                elif self.layer_idx >= self.model_ref.Qformer.config.num_hidden_layers // 2 - 2 and self.layer_idx < self.model_ref.Qformer.config.num_hidden_layers - 1:
                    if 'A' in self.model_ref.layer_attention_info and 'B' in self.model_ref.layer_attention_info:
                        A = self.model_ref.layer_attention_info['A']
                        B = self.model_ref.layer_attention_info['B']
                        
                        # 获取敏感区域和非敏感区域掩码
                        sensitive_mask = self.model_ref.layer_attention_info.get('sensitive_mask')
                        non_sensitive_mask = self.model_ref.layer_attention_info.get('non_sensitive_mask')
                        
                        # 对视觉敏感区域和非敏感区域进行差异化加权调整
                        adjusted_weights = apply_attention_weighting(
                            attn_weights,
                            image_token_start,
                            image_token_end,
                            A,
                            B,
                            sensitive_mask=sensitive_mask,
                            non_sensitive_mask=non_sensitive_mask,
                            a1=self.model_ref.scatr_config['attention_weight_a1'],  # 增强敏感区域的系数
                            a2=self.model_ref.scatr_config['attention_weight_a2'],  # 减弱非敏感区域的系数
                            w1=self.model_ref.scatr_config['attention_weight_w1'],  # 原始注意力的保留比例
                            layer_idx=self.layer_idx
                        )
                        
                        # 从原始输出中获取value_states
                        # 由于Q-Former的结构，我们需要重新计算value_states
                        value_layer = self.value(encoder_hidden_states)
                        value_layer = self.transpose_for_scores(value_layer)
                        
                        # 用修正后的权重重新计算注意力输出
                        bsz, num_heads, q_len, _ = adjusted_weights.shape
                        new_attn_output = torch.matmul(adjusted_weights, value_layer)  # [bsz, num_heads, q_len, head_dim]
                        
                        new_attn_output = new_attn_output.transpose(1, 2).contiguous().view(bsz, q_len, -1)  # [bsz, q_len, hidden_size]
                        
                        # 应用输出投影
                        new_attn_output = self.output.dense(new_attn_output)
                        new_attn_output = self.output.dropout(new_attn_output)
                        new_attn_output = self.output.LayerNorm(new_attn_output + hidden_states)
                        
                        # 更新注意力输出
                        attn_output = new_attn_output
                        attn_weights = adjusted_weights
                        
        except Exception as e:
            print(f"Error in SCATR attention modulation for Q-Former cross-attention layer {self.layer_idx}: {e}")
        
        # 返回结果
        if output_attentions:
            return (attn_output, attn_weights) + outputs[2:]
        else:
            return (attn_output,) + outputs[1:]
    
    # 替换Q-Former中所有具有跨注意力的层
    applied_layers = 0
    for layer_idx, layer in enumerate(model.Qformer.bert.encoder.layer):
        if hasattr(layer, 'crossattention') and layer.has_cross_attention:
            # 启用注意力保存功能
            # layer.crossattention.self.save_attention = True
            # 保存原始forward方法
            layer.crossattention.self.original_forward = layer.crossattention.self.forward
            # 保存模型实例引用
            layer.crossattention.self.model_ref = model
            # 保存层索引
            layer.crossattention.self.layer_idx = layer_idx
            # 保存输出层引用
            layer.crossattention.self.output = layer.crossattention.output
            # 保存value投影层引用
            layer.crossattention.self.value = layer.crossattention.self.value
            # 保存transpose_for_scores方法引用
            layer.crossattention.self.transpose_for_scores = layer.crossattention.self.transpose_for_scores
            
            # 替换forward方法
            layer.crossattention.self.forward = types.MethodType(custom_cross_attention_forward, layer.crossattention.self)
            applied_layers += 1
    
    print(f"SCATR integrated with Q-Former's cross-attention layers successfully! Applied to {applied_layers} layers.")
    return model

def apply_scatr_to_model(model, attention_weight_a1=0.5, attention_weight_a2=0.7):
    config = {
        'attention_weight_a1': attention_weight_a1,
        'attention_weight_a2': attention_weight_a2,
    }
    return integrate_scatr_with_model(model, config)