import torch
from typing import Optional, Tuple, List

class StaticKVCache:
    """
    静态预分配的 KV Cache，用于推理期间的高效存取。
    避免了内存碎片和动态分配的开销。
    
    布局： [n_layers, max_batch_size, n_kv_heads, max_seq_len, head_dim]
    """
    def __init__(self, 
                 max_batch_size: int, 
                 max_seq_len: int, 
                 n_layers: int, 
                 n_kv_heads: int, 
                 head_dim: int,
                 dtype: torch.dtype = torch.bfloat16,
                 device: str = "cuda"):
        
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device
        
        # 预分配内存
        self.k_cache = torch.zeros(
            (n_layers, max_batch_size, n_kv_heads, max_seq_len, head_dim),
            dtype=dtype,
            device=device
        )
        
        self.v_cache = torch.zeros(
            (n_layers, max_batch_size, n_kv_heads, max_seq_len, head_dim),
            dtype=dtype,
            device=device
        )
        
        # 影子缓存 (Shadow Cache)
        # 用于 Stream B 存储推测的 KV，避免污染主缓存
        # 形状: [n_layers, max_batch_size, n_kv_heads, 1, head_dim]
        # 仅存储 1 个 token 的草稿
        self.draft_k_buffer = torch.zeros(
            (n_layers, max_batch_size, n_kv_heads, 1, head_dim),
            dtype=dtype,
            device=device
        )
        self.draft_v_buffer = torch.zeros(
            (n_layers, max_batch_size, n_kv_heads, 1, head_dim),
            dtype=dtype,
            device=device
        )
        
        # 记录当前每个 batch 元素的序列长度
        self.current_seq_len = 0
        
    def update(self, 
               key_states: torch.Tensor, 
               value_states: torch.Tensor, 
               layer_idx: int, 
               position_ids: torch.LongTensor,
               is_draft: bool = False):
        """
        使用新 token 更新缓存。
        
        参数：
            key_states: [batch, kv_heads, seq_len, head_dim]
            value_states: [batch, kv_heads, seq_len, head_dim]
            layer_idx: 当前层索引
            position_ids: [batch, seq_len] - 写入的位置信息
            is_draft: 是否为草稿模式（Stream B）。如果是，写入影子 Buffer。
        返回：
            (history_k, history_v)：用于注意力的完整 KV 历史。
        """
        # 支持预写入时的 chunk 更新
        # position_ids 的形状: [batch, seq_len]
        
        # 目前假设 batch_size=1
        seq_len = position_ids.shape[1]
        
        if seq_len == 1:
            if is_draft:
                # --- 草稿模式 (Stream B) ---
                # 写入影子 Buffer，不修改主 Cache
                # draft_buffer[layer_idx]: [batch, heads, 1, dim]
                # key_states: [batch, heads, 1, dim]
                self.draft_k_buffer[layer_idx].copy_(key_states)
                self.draft_v_buffer[layer_idx].copy_(value_states)
                
                # 返回：主 Cache (历史) + 影子 Buffer (当前)
                # 注意：为了支持 Graph，这里不能做 cat 操作，必须返回固定形状的 Tensor
                # 但 Attention 需要看到完整的历史。
                # 方案：
                # 1. 临时将影子写入主 Cache 的末尾（假设 position_ids 指向末尾）
                #    风险：如果预测失败，需要回滚。
                # 2. 返回主 Cache，但告诉 Attention 最后一个 token 在影子 Buffer 里。
                #    太复杂，需要改 Model。
                # 3. (采用) 既然是 Static Cache，我们总是写入主 Cache 的指定位置。
                #    对于 Draft，我们写入主 Cache 的 `position_ids` 位置。
                #    如果 Miss，我们在 Python 层“回滚”指针即可（数据脏了没关系，下次会被覆盖）。
                #    
                #    修正：如果 Stream A 和 Stream B 同时运行：
                #    Stream A 写 Layer 29-36 (Token i)
                #    Stream B 写 Layer 0-28 (Token i+1)
                #    它们写的 Layer 不同，位置也不同 (pos vs pos+1)。
                #    所以它们可以直接写主 Cache！互不冲突！
                #    
                #    唯一的问题是：如果 Token i+1 预测错了，主 Cache 里 Layer 0-28 的 pos+1 位置就脏了。
                #    但这没关系！因为下次计算正确的 Token i+1 时，会覆盖这些位置。
                #    只要我们不把 `current_seq_len` 永久增加，这些脏数据就是无效的。
                
                # 结论：不需要物理的 Shadow Buffer，直接写主 Cache 即可。
                # 只要 Stream A 和 Stream B 不写同一层的同一位置（显然不会）。
                pass
            
            # 使用 Tensor 索引以支持 CUDA Graph (避免 .item() 同步)
            # 确保 pos_tensor 在正确的设备上
            pos_tensor = position_ids[0, 0].view(1, 1, 1, 1).to(self.device) 
            
            # 使用 scatter_ 替代高级索引，以更好地支持 CUDA Graph
            # k_cache[layer_idx] shape: [batch, heads, max_seq, dim]
            # key_states shape: [batch, heads, 1, dim]
            
            batch_size, n_heads, _, head_dim = key_states.shape
            
            # 构造 index tensor: [batch, heads, 1, dim]
            # 所有位置都是 pos
            index = pos_tensor.expand(batch_size, n_heads, 1, head_dim)
            
            self.k_cache[layer_idx].scatter_(2, index, key_states)
            self.v_cache[layer_idx].scatter_(2, index, value_states)
            
            # 返回完整 Cache (Static Shape) 以支持 Graph
            # 调用者 (Attention) 需要负责 Masking
            return (
                self.k_cache[layer_idx],
                self.v_cache[layer_idx]
            )
        else:
            # 预写入 / chunk 更新
            start_pos = position_ids[0, 0].item()
            end_pos = start_pos + seq_len

            if (start_pos < 0) or (end_pos > self.max_seq_len):
                print(f"[StaticKVCache.update] ERROR: chunk start={start_pos}, end={end_pos}, "
                      f"max_seq_len={self.max_seq_len}, layer={layer_idx}, "
                      f"position_ids_device={position_ids.device}, "
                      f"k_shape={tuple(key_states.shape)}, v_shape={tuple(value_states.shape)}",
                      flush=True)
            self.k_cache[layer_idx, :, :, start_pos:end_pos, :] = key_states
            self.v_cache[layer_idx, :, :, start_pos:end_pos, :] = value_states
            
            return (
                self.k_cache[layer_idx, :, :, :end_pos, :],
                self.v_cache[layer_idx, :, :, :end_pos, :]
            )

    def get_seq_length(self):
        return self.current_seq_len

