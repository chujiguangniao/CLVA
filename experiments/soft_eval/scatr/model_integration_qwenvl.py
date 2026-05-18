import torch
import torch.nn as nn
import types
import torch.nn.functional as F
import numpy as np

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
            z_score_threshold = 3  # 可以根据需要调整阈值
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
            z_score_threshold = 3  # 可以根据需要调整阈值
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
        weighting_mask[sensitive_mask_expanded] = 5  # 增强敏感区域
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
    
    def custom_cross_attention_forward(self, hidden_states, rotary_pos_emb=None, rotary_pos_emb_scaled=None, 
                                        registered_causal_mask=None, layer_past=None, attention_mask=None, 
                                        head_mask=None, encoder_hidden_states=None, encoder_attention_mask=None, 
                                        output_attentions=False, use_cache=False, past_attns=None, layer_idx=None, 
                                        gamma=None, adaptive_mask=False, position_ids=None, key_pos=None, 
                                        modi_pos=False, low_angle=False, layer_past_without_pos=None):
        # 确保output_attentions为True以获取注意力权重
        original_output_attentions = output_attentions
        output_attentions = True
        
        # 调用原始forward，获取注意力输出、权重和past_key_value
        outputs = self.original_forward(
            hidden_states, rotary_pos_emb, rotary_pos_emb_scaled, registered_causal_mask, 
            layer_past, attention_mask, head_mask, encoder_hidden_states, encoder_attention_mask, 
            output_attentions, use_cache, past_attns, layer_idx, gamma, adaptive_mask, 
            position_ids, key_pos, modi_pos, low_angle, layer_past_without_pos, accel=True
        )
        
        # 解析输出 - QWenAttention的输出格式：(attn_output, present, *outputs) 或 (attn_output, *outputs)
        # 确保获取attn_weights_all
        attn_output = outputs[0]
        present = outputs[1] if len(outputs) >= 2 and isinstance(outputs[1], torch.Tensor) else None
        
        # 查找注意力权重，它应该是最后一个返回值
        attn_weights = None
        for output in outputs[2:]:
            if isinstance(output, torch.Tensor) and output.ndim == 4:
                attn_weights = output
                attn_weights = F.softmax(attn_weights, dim=-1)
                break
        
        try:
            # 对于Qwen-VL的注意力，我们需要处理自注意力中的图像token
            if attn_weights is not None:
                batch_size, num_heads, seq_len_q, seq_len_k = attn_weights.shape
                
                # 处理key_pos为空的情况，参考modeling_qwen.py的实现
                if key_pos is None or len(key_pos) == 0:
                    # 尝试从input_ids中获取图像token的位置
                    try:
                        # 检查是否有input_ids参数
                        if 'input_ids' in locals() and input_ids is not None:
                            # 使用Qwen-VL的方式查找图像token位置
                            image_start_id = self.model_ref.config.visual['image_start_id']
                            image_end_id = self.model_ref.config.visual['image_start_id'] + 1
                            
                            _, bos_pos_ind = torch.where(input_ids == image_start_id)
                            _, eos_pos_ind = torch.where(input_ids == image_end_id)
                            
                            if bos_pos_ind.numel() > 0 and eos_pos_ind.numel() > 0:
                                key_pos = [{"image_token_start": bos_pos_ind.to(input_ids.device) + 1, "image_token_end": eos_pos_ind.to(input_ids.device)}]
                                print(f"INFO: Generated key_pos from input_ids for layer {self.layer_idx}: {key_pos}")
                            else:
                                print(f"Warning: No image token positions found in input_ids for layer {self.layer_idx}")
                                return outputs
                        else:
                            print(f"Warning: No input_ids available to determine image token positions for layer {self.layer_idx}")
                            return outputs
                    except Exception as e:
                        print(f"Error generating key_pos from input_ids for layer {self.layer_idx}: {e}")
                        return outputs
                
                # 从key_pos获取图像token的位置
                try:
                    image_token_start = key_pos[0]['image_token_start']
                    image_token_end = key_pos[0]['image_token_end']

                except:
                    print(f"Warning: No image token positions available in key_pos for layer {self.layer_idx}")
                    return outputs

                # 第一层存储非敏感头均值A和非敏感区域掩码
                if self.layer_idx == 1:  # 索引从0开始
                    _, A, _, non_sensitive_mask = calculate_head_attention_averages(attn_weights, image_token_start, image_token_end)
                    self.model_ref.layer_attention_info['A'] = A  # [bsz, IMG_LEN]
                    self.model_ref.layer_attention_info['non_sensitive_mask'] = non_sensitive_mask  # [bsz, IMG_LEN]
                
                # 中间层存储敏感头均值B和敏感区域掩码
                elif self.layer_idx == self.model_ref.config.num_hidden_layers // 2 - 1:  # 索引从0开始
                    B, _, sensitive_mask, _ = calculate_head_attention_averages(attn_weights, image_token_start, image_token_end)
                    self.model_ref.layer_attention_info['B'] = B  # [bsz, IMG_LEN]
                    self.model_ref.layer_attention_info['sensitive_mask'] = sensitive_mask  # [bsz, IMG_LEN]

                # 最后几层校正注意力权重
                elif self.layer_idx > self.model_ref.config.num_hidden_layers // 2 - 1 and self.layer_idx < self.model_ref.config.num_hidden_layers-1:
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
                            layer_idx=self.layer_idx
                        )
                        
                        
                        if not hasattr(self, 'c_attn') or self.c_attn is None:
                            raise RuntimeError(f"FATAL ERROR: Cannot find the combined projection layer (c_attn) for layer {self.layer_idx}. SCATR cannot proceed.")
                        
                        # [B, L, H] -> [B, L, 3*H]
                        qkv_flat = self.c_attn(hidden_states) 
                        
                        hidden_size = self.num_heads * self.head_dim
                        
                        # 精确分割 Q, K, V
                        # 假定 c_attn 的输出是 Q, K, V 的拼接
                        qkv_flat_split = qkv_flat.split(hidden_size, dim=-1)
                        
                        # V 是第三个元素 [B, L, H]
                        # ⚠️ 注意 Qwen-VL 的 c_attn 投影结果是 (Q, K, V) 的拼接
                        value_states_flat = qkv_flat_split[2] 
                        
                        # 形状转换：[B, L, H] -> [B, N_kv_head, L, D_head]
                        bsz, q_len, _ = value_states_flat.shape
                        
                        value_states = value_states_flat.view(
                            bsz, q_len, self.num_key_value_heads, self.head_dim 
                        ).transpose(1, 2) # [B, N_kv_head, L, D_head]
                        
                        # GQA/MQA 重复
                        if self.num_heads != self.num_key_value_heads:
                            value_states = self._repeat_kv(value_states, self.num_key_value_groups)
                        
                        # --- 2. 重新计算注意力输出 ---
                        # adjusted_weights 形状：[B, N_head, Q_len, K_len]
                        # value_states 形状：[B, N_head, K_len, D_head]
                        new_attn_output = torch.matmul(adjusted_weights, value_states)
                        
                        # 3. 调整注意力输出的形状
                        new_attn_output = new_attn_output.transpose(1, 2).contiguous().view(bsz, q_len, -1)
                        
                        # 4. 应用输出投影 c_proj
                        if hasattr(self, 'c_proj') and self.c_proj is not None:
                            new_attn_output = self.c_proj(new_attn_output)
                            
                        # 5. 更新输出
                        attn_output = new_attn_output
                        attn_weights = adjusted_weights
                        
                        # print(f"Attention weights adjusted for layer {self.layer_idx}")
        except Exception as e:
            print(f"Error in SCATR attention modulation for cross-attention layer {self.layer_idx}: {e}")
        
        # 如果原始函数没有请求输出注意力权重，则将其从返回值中移除
        if not original_output_attentions:
            # 移除注意力权重，它应该是最后一个返回值
            new_outputs = []
            for output in outputs:
                if not (isinstance(output, torch.Tensor) and output.ndim == 4):
                    new_outputs.append(output)
            outputs = tuple(new_outputs)
        
        # 返回结果
        if original_output_attentions:
            return (attn_output, attn_weights) + outputs[2:]
        else:
            return (attn_output,) + outputs[1:]
    
    # 替换Qwen-VL中所有具有注意力的层
    applied_layers = 0
    for layer_idx, layer in enumerate(model.transformer.h):
        if hasattr(layer, 'attn') and layer.attn is not None:
            # 保存原始forward方法
            layer.attn.original_forward = layer.attn.forward
            # 保存模型实例引用
            layer.attn.model_ref = model
            # 保存层索引
            layer.attn.layer_idx = layer_idx
            # 保存输出投影层引用
            layer.attn.out_proj = layer.attn.c_proj
            # 保存value投影层引用
            layer.attn.value_proj = None  # QWenAttention没有单独的value_proj
            # 保存头维度
            layer.attn.head_dim = layer.attn.head_dim
            # 为当前层创建key_pos信息模板
            layer.attn.key_pos = [{"image_token_start": 0, "image_token_end": 0}]
            

            # 如果模型内部没有 num_key_value_heads，则默认它等于 num_heads
            if not hasattr(layer.attn, 'num_key_value_heads'):
                layer.attn.num_key_value_heads = layer.attn.num_heads 
            
            # 如果模型内部没有 num_key_value_groups，则默认它等于 1
            # num_key_value_groups = num_heads / num_key_value_heads
            if not hasattr(layer.attn, 'num_key_value_groups'):
                layer.attn.num_key_value_groups = 1 
                
            # 修复 _repeat_kv 辅助函数（如果您在 LLaVA 版本中使用了它，则在 Qwen 中也需要）
            def _repeat_kv(self, key_value, num_key_value_groups):
                # 这是标准 Llama/LLaVA 模型的 _repeat_kv 逻辑
                bsz, num_key_value_heads, seq_len, head_dim = key_value.shape
                if num_key_value_groups == 1: # 标准 MHA
                    return key_value
                # GQA/MQA 逻辑
                key_value = key_value[:, :, None, :, :].expand(bsz, num_key_value_heads, num_key_value_groups, seq_len, head_dim)
                return key_value.reshape(bsz, num_key_value_heads * num_key_value_groups, seq_len, head_dim)
            
            if not hasattr(layer.attn, '_repeat_kv'):
                layer.attn._repeat_kv = types.MethodType(_repeat_kv, layer.attn)
            # 替换forward方法
            layer.attn.forward = types.MethodType(custom_cross_attention_forward, layer.attn)
            applied_layers += 1
    
    print(f"SCATR integrated with Qwen-VL's cross-attention layers successfully! Applied to {applied_layers} layers.")
    return model

def apply_scatr_to_model(model, attention_weight_a1=0.5, attention_weight_a2=0.7):
    config = {
        'attention_weight_a1': attention_weight_a1,
        'attention_weight_a2': attention_weight_a2,
    }
    return integrate_scatr_with_model(model, config)