import torch
from typing import Optional, Tuple, List

class StaticKVCache:
    """
    静态预分配的KV缓存，用于高效推理。
    避免内存碎片和动态内存分配带来的性能开销。
    
    缓存布局：[层数, 最大批次大小, KV头数, 最大序列长度, 头维度]
    """
    def __init__(self, 
                 max_batch_size: int,          # 最大批次大小
                 max_seq_len: int,             # 最大序列长度
                 n_layers: int,                # 模型层数
                 n_kv_heads: int,              # KV注意力头数
                 head_dim: int,                # 每个注意力头的维度
                 dtype: torch.dtype = torch.bfloat16,  # 缓存数据类型（默认bf16）
                 device: str = "cuda"):        # 缓存存储设备（默认CUDA）
        
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device
        
        # 预分配KV缓存内存（一次性分配，避免动态扩容）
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
        
        # 跟踪每个批次元素的当前序列长度
        self.current_seq_len = 0
        
    def update(self, 
               key_states: torch.Tensor,      # 新Token的键状态
               value_states: torch.Tensor,    # 新Token的值状态
               layer_idx: int,                # 当前要更新的层索引
               position_ids: torch.LongTensor):  # 要写入的位置ID
        """
        使用新生成的Token更新缓存。
        
        参数：
            key_states: 键状态张量，形状为 [批次大小, KV头数, 序列长度, 头维度]
            value_states: 值状态张量，形状为 [批次大小, KV头数, 序列长度, 头维度]
            layer_idx: 当前更新的层索引
            position_ids: 位置ID张量，形状为 [批次大小, 序列长度] - 要写入缓存的位置
            
        返回：
            (history_k, history_v): 完整的KV历史（包含新Token），供注意力计算使用。
        """
        # 支持预填充（prefill）阶段的分块更新
        # position_ids: [批次大小, 序列长度]
        
        # 当前暂时假设批次大小为1
        seq_len = position_ids.shape[1]
        
        if seq_len == 1:
            # 单Token更新（推理阶段的逐Token生成）
            pos = position_ids[0, 0].item()
            self.k_cache[layer_idx, :, :, pos:pos+1, :] = key_states
            self.v_cache[layer_idx, :, :, pos:pos+1, :] = value_states
            
            # 返回包含新Token的完整历史缓存
            return (
                self.k_cache[layer_idx, :, :, :pos+1, :],
                self.v_cache[layer_idx, :, :, :pos+1, :]
            )
        else:
            # 多Token更新（预填充/分块更新阶段）
            start_pos = position_ids[0, 0].item()
            end_pos = start_pos + seq_len
            
            self.k_cache[layer_idx, :, :, start_pos:end_pos, :] = key_states
            self.v_cache[layer_idx, :, :, start_pos:end_pos, :] = value_states
            
            # 返回包含新Token的完整历史缓存
            return (
                self.k_cache[layer_idx, :, :, :end_pos, :],
                self.v_cache[layer_idx, :, :, :end_pos, :]
            )

    def get_seq_length(self):
        """获取当前缓存中存储的序列长度"""
        return self.current_seq_len

class ShadowKVCache:
    """
    用于投机执行（Stream B/草稿流）的轻量级缓存包装类。
    从主静态KV缓存读取历史数据，但将新数据写入临时缓冲区。
    
    用于在不污染主缓存的前提下“草稿式”生成下一个Token。
    """
    def __init__(self, main_cache: StaticKVCache):
        self.main_cache = main_cache  # 主KV缓存（只读）
        self.local_k = {}  # 本地临时键缓存 {层索引: 张量}
        self.local_v = {}  # 本地临时值缓存 {层索引: 张量}
        
    def update(self, 
               key_states: torch.Tensor, 
               value_states: torch.Tensor, 
               layer_idx: int, 
               position_ids: torch.LongTensor):
        """
        从主缓存读取历史数据，将新Token追加到本地缓存，
        并返回拼接后的完整缓存视图（供注意力计算使用）。
        """
        # 1. 从主缓存读取历史数据
        # 需要读取到当前位置（不包含新Token）的历史数据
        # position_ids: [批次大小, 序列长度]
        # 假设Stream B草稿阶段的批次大小为1、序列长度为1
        pos = position_ids[0, 0].item()
        
        # 主缓存中包含到`pos`位置（不包含）的有效数据
        history_k = self.main_cache.k_cache[layer_idx, :, :, :pos, :]
        history_v = self.main_cache.v_cache[layer_idx, :, :, :pos, :]
        
        # 2. 将新Token存储到本地缓存（不写入主缓存）
        self.local_k[layer_idx] = key_states
        self.local_v[layer_idx] = value_states
        
        # 3. 返回拼接后的缓存视图（历史+新Token）供注意力计算
        # key_states: [批次大小, 头数, 1, 维度]
        return (
            torch.cat([history_k, key_states], dim=2),
            torch.cat([history_v, value_states], dim=2)
        )

    def merge_to_main(self, position_ids: torch.LongTensor):
        """
        将本地缓存的草稿Token提交到主缓存。
        仅在草稿Token验证通过（命中）时调用。
        """
        pos = position_ids[0, 0].item()
        
        for layer_idx in self.local_k:
            k = self.local_k[layer_idx]
            v = self.local_v[layer_idx]
            
            # 将本地缓存的Token写入主缓存的指定位置
            # 确保不超出主缓存的最大序列长度
            if pos < self.main_cache.max_seq_len:
                self.main_cache.k_cache[layer_idx, :, :, pos:pos+1, :] = k
                self.main_cache.v_cache[layer_idx, :, :, pos:pos+1, :] = v
            
        # 清空本地缓存
        self.local_k.clear()
        self.local_v.clear()
        
    def clear(self):
        """
        丢弃本地缓存的草稿数据。
        仅在草稿Token验证失败（未命中）时调用。
        """
        self.local_k.clear()
        self.local_v.clear()
        
    def __init__(self, main_cache: StaticKVCache):
        self.main_cache = main_cache  # 主KV缓存（只读）
        self.local_k = {}  # 本地临时键缓存 {层索引: 张量}
        self.local_v = {}  # 本地临时值缓存 {层索引: 张量}
        
    def update(self, 
               key_states: torch.Tensor, 
               value_states: torch.Tensor, 
               layer_idx: int, 
               position_ids: torch.LongTensor):
        """
        从主缓存读取历史数据，将新Token追加到本地缓存，
        并返回拼接后的完整缓存视图（供注意力计算使用）。
        """
        # 1. 从主缓存读取历史数据
        # 需要读取到当前位置（不包含新Token）的历史数据
        pos = position_ids[0, 0].item()
        
        # 如果我们正在生成T_{i+1}，其位置是`seq_len`，
        # 主缓存中包含T_0...T_i，即数据到`seq_len`位置（不包含）
        # 因此读取[:pos, :]范围的历史数据
        history_k = self.main_cache.k_cache[layer_idx, :, :, :pos, :]
        history_v = self.main_cache.v_cache[layer_idx, :, :, :pos, :]
        
        # 2. 将新草稿Token与历史数据拼接
        # key_states: [批次大小, 头数, 1, 维度]
        
        # 注意：不写入主缓存，仅返回拼接后的视图供注意力计算
        # 但需要将新Token存储到本地，以便后续验证通过时合并到主缓存
        self.local_k[layer_idx] = key_states
        self.local_v[layer_idx] = value_states
        
        # 返回供注意力计算的完整序列
        return (
            torch.cat([history_k, key_states], dim=2),
            torch.cat([history_v, value_states], dim=2)
        )

    def merge_to_main(self, position_ids: torch.LongTensor):
        """
        将本地缓存的草稿Token提交到主缓存。
        仅在草稿Token验证通过（命中）时调用。
        """
        pos = position_ids[0, 0].item()
        
        for layer_idx in self.local_k:
            k = self.local_k[layer_idx]
            v = self.local_v[layer_idx]
            
            # 将本地缓存的Token写入主缓存的指定位置
            self.main_cache.k_cache[layer_idx, :, :, pos:pos+1, :] = k
            self.main_cache.v_cache[layer_idx, :, :, pos:pos+1, :] = v
            
        # 清空本地缓存
        self.local_k.clear()
        self.local_v.clear()
