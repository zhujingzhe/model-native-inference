import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple

class Qwen3RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden_states):
        # 为了支持 CUDA Graph 捕获，避免在前向过程中做显式的 dtype 转换（.to(torch.float32)）
        # 直接在输入的 dtype 上计算 RMSNorm，以减少 capture 时不支持的内核或分配。
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        # self.weight 的形状为 [hidden_size]，会在最后一维自动广播
        return self.weight * hidden_states

class Qwen3RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=40960, base=1000000):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        
        # 预先计算 cos/sin
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float().to("cuda") / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        
        # 缓存 cos/sin
        self._set_cos_sin_cache(max_position_embeddings)

    def _set_cos_sin_cache(self, seq_len):
        self.max_seq_len_cached = seq_len
        t = torch.arange(self.max_seq_len_cached, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        # 与 Llama 不同，Qwen 可能采用不同的拼接方式？
        # 标准 RoPE：cat(t, t) 通常用于 rotate_half 实现
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().to(torch.bfloat16), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(torch.bfloat16), persistent=False)

    def forward(self, x, position_ids):
        # x 的形状: [batch, heads, seq_len, head_dim]
        # position_ids 的形状: [batch, seq_len]
        
        # 简单查表
        # 推理时通常 batch_size=1，但保持通用性
        # cos/sin 的形状: [max_seq, dim]
        
        # 根据 position_ids 选择
        # 展平 position_ids 方便索引
        # [batch, seq] -> [batch*seq]（展平）
        
        # 推理阶段通常只有 1 个 token，因此 position_ids 是 [1, 1]
        
        if position_ids.device != self.cos_cached.device:
             position_ids = position_ids.to(self.cos_cached.device)

        cos = self.cos_cached[position_ids].unsqueeze(1) # 形状为 [batch, 1, seq, dim]
        sin = self.sin_cached[position_ids].unsqueeze(1)
        
        return cos, sin

def rotate_half(x):
    """将输入的隐藏维度一分为二并旋转。"""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin):
    # q, k 的形状: [batch, heads, seq, dim]
    # cos, sin 的形状: [batch, 1, seq, dim]
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

class Qwen3MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config['hidden_size']
        self.intermediate_size = config['intermediate_size']
        
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        # self.act_fn = F.silu
        # 使用显式实现以避免 CUDA Graph 捕获问题
        self.act_fn = lambda x: x * torch.sigmoid(x)

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

class Qwen3Attention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config['hidden_size']
        self.num_heads = config['num_attention_heads']
        self.head_dim = config['head_dim']
        self.num_kv_heads = config['num_key_value_heads']
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        
        # Qwen3 是否在 Q 和 K 上都用了 RMSNorm？
        # 参考之前的调试输出："query_states = self.q_norm(self.q_proj(hidden_states)...)"
        # 所以 Qwen3 在 Q 和 K 上都使用了 RMSNorm。
        # 注意报错说 tensor a (4096) 与 tensor b (128) 要匹配。
        # 4096 是 num_heads * head_dim (32 * 128)，128 是 head_dim。
        # Norm 是按 head_dim 维度做的，所以权重应该是 [dim]，而非 [num_heads, dim]。
        # HF 实现通常定义为 `RMSNorm(head_dim)`，因此这里也使用 head_dim。
        
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=1e-6)
        
        # Pre-allocate indices for masking to avoid arange in forward
        # Assuming max_seq_len is reasonable, e.g., 32k or config based.
        # Since we don't have max_seq_len in config here easily without passing it,
        # we can lazy init or just allocate a large enough buffer.
        # For now, let's allocate 8192 which is enough for our tests.
        self.register_buffer("mask_indices", torch.arange(8192).view(1, 1, 1, -1), persistent=False)

    def forward(self, hidden_states, position_ids, kv_cache=None, rotary_emb=None):
        # hidden_states 的形状: [batch, seq_len, hidden_size]
        batch_size, seq_len, _ = hidden_states.shape
        
        # 1. 投影
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        
        # 2. 为规范化重塑 [batch, seq, heads*dim] -> [batch, seq, heads, dim]
        # 通常 Norm 是在整个 head_dim 上执行的。
        # 调试输出显示 q_norm 输入的形状为 torch.Size([1, 15, 32, 128])
        # 所以我们在 Norm 前就进行 reshape。
        
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = k.view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        v = v.view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        
        # 3. 执行 Norm
        q = self.q_norm(q)
        k = self.k_norm(k)
        
        # 4. 转置以便 Attention： [batch, heads, seq, dim]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # 5. RoPE 操作
        if rotary_emb is not None:
            cos, sin = rotary_emb(v, position_ids) # v 只是提供形状/设备信息
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            
        # 6. 更新 KV Cache
        if kv_cache is not None:
            k, v = kv_cache.update(k, v, self.layer_idx, position_ids)
            
        # 7. GQA：必要时重复 KV heads
        # FlashAttention 原生支持 GQA，但如果直接用 scaled_dot_product_attention 可能需要额外扩展
        # 如果不使用 flash_attn 库，PyTorch 2.0 的 SDPA 只在输入可广播时才支持 GQA。
        # 通常 q 为 [batch, num_heads, seq, dim]，k/v 为 [batch, kv_heads, seq, dim]
        # 当 num_heads != kv_heads 时，我们需做重复扩展。
        
        if self.num_kv_groups > 1:
            # 扩展 K/V 以匹配 Q 的 head 数
            # k 的形状: [batch, kv_heads, seq, dim] -> [batch, kv_heads, groups, seq, dim] -> [batch, heads, seq, dim]
            k = k[:, :, None, :, :].expand(batch_size, self.num_kv_heads, self.num_kv_groups, k.shape[-2], self.head_dim).reshape(batch_size, self.num_heads, k.shape[-2], self.head_dim)
            v = v[:, :, None, :, :].expand(batch_size, self.num_kv_heads, self.num_kv_groups, v.shape[-2], self.head_dim).reshape(batch_size, self.num_heads, v.shape[-2], self.head_dim)
            
        # 8. Attention
        # 如果 is_causal=True，SDPA 会自动处理因果掩码
        # 推理时有缓存，因此会关注所有历史 token。
        # q 形状为 [batch, heads, 1, dim]，k 是 [batch, heads, seq_len_total, dim]
        # 因为要关注可见的全部内容，不额外提供 causal mask。
        
        # 补充：对于 prefill（q.shape[2] > 1），确实需要因果掩码
        # 而 decode（q.shape[2] == 1）则关注所有历史，所以 is_causal=False。
        
        attn_mask = None
        # 处理 Static Cache 的 Masking (当 k 是满 buffer 时)
        if kv_cache is not None and q.shape[2] == 1:
            # Decoding 阶段
            current_pos = position_ids[:, -1] # [batch]
            max_k_len = k.shape[2]
            
            # 如果 k 的长度超过了当前位置+1，说明是 Static Cache (包含 padding/garbage)
            # 或者简单的判断：如果 k.shape[2] == kv_cache.max_seq_len
            # 这里用 tensor 比较以支持 Graph
            # 注意：为了通用性，我们总是计算 mask，如果 k 是动态增长的，这个 mask 也是对的 (全 True)
            # 但为了性能，只在必要时计算
            
            # 在 Graph 模式下，形状是静态的，所以 max_k_len 是固定的 max_seq_len
            # 我们需要一个 mask: [batch, 1, 1, max_k_len]
            
            # 只有当 k 确实比需要的长时才 mask
            # 但在 Graph 模式下，我们无法用 if 判断 tensor 值 (current_pos)
            # 不过 max_k_len 是 int (shape)，current_pos 是 tensor。
            # 我们可以比较 max_k_len 和 current_pos 的最大可能值? 不行。
            
            # 简单策略：如果 k 很大 (比如 > 128 且 > current_pos)，就 mask。
            # 但最稳妥的是：只要是 decode 且有 kv_cache，就检查是否需要 mask。
            # 既然我们修改了 clean_cache 返回 full buffer，那么 k.shape[2] 总是 max_seq_len。
            # 所以必须 mask。
            
            if k.shape[2] > 1: # 只要 k 不是空的
                 # Use pre-allocated indices
                 max_k_len = k.shape[2]
                 if max_k_len > self.mask_indices.shape[-1]:
                     # Fallback if sequence is too long (should not happen in this test)
                     indices = torch.arange(max_k_len, device=k.device).view(1, 1, 1, -1)
                 else:
                     indices = self.mask_indices[:, :, :, :max_k_len]
                 
                 # mask: [batch, 1, 1, max_k_len]
                 attn_mask = indices <= current_pos.view(-1, 1, 1, 1)
        
        # DEBUG: Disable mask to check Graph compatibility
        # attn_mask = None
        
        is_causal = q.shape[2] > 1
        
        # 如果提供了 attn_mask，is_causal 必须为 False (SDPA 要求)
        if attn_mask is not None:
            is_causal = False
            
        attn_output = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
        
        # 9. 输出投影
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(batch_size, seq_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)
        
        return attn_output

class Qwen3DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config['hidden_size']
        self.self_attn = Qwen3Attention(config, layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(self.hidden_size, eps=config['rms_norm_eps'])
        self.post_attention_layernorm = Qwen3RMSNorm(self.hidden_size, eps=config['rms_norm_eps'])

    def forward(self, hidden_states, position_ids, kv_cache=None, rotary_emb=None):
        # 注意力模块
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, position_ids, kv_cache, rotary_emb)
        hidden_states = residual + hidden_states
        
        # MLP 模块
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        
        return hidden_states

class CleanQwen3Model(nn.Module):
    """
    手工实现的 Qwen3 模型，便于精细控制执行（例如并行推理的分段执行）。
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.vocab_size = config['vocab_size']
        self.hidden_size = config['hidden_size']
        
        self.embed_tokens = nn.Embedding(self.vocab_size, self.hidden_size)
        self.layers = nn.ModuleList([
            Qwen3DecoderLayer(config, i) for i in range(config['num_hidden_layers'])
        ])
        self.norm = Qwen3RMSNorm(self.hidden_size, eps=config['rms_norm_eps'])
        self.rotary_emb = Qwen3RotaryEmbedding(config['head_dim'], base=config['rope_theta'])
        
    def forward(self, input_ids=None, position_ids=None, kv_cache=None, hidden_states=None, start_layer=0, end_layer=None):
        """
        支持分段执行的前向过程。
        
        参数：
            input_ids: [batch, seq_len]（当 start_layer=0 时必需）
            position_ids: [batch, seq_len]
            kv_cache: StaticKVCache 实例
            hidden_states: [batch, seq_len, hidden_size]（当 start_layer>0 时必需）
            start_layer: 开始计算的层索引（包含）。
            end_layer: 结束计算的层索引（不包含），None 表示运行到末尾。
        """
        if start_layer == 0:
            if hidden_states is None:
                if input_ids is None:
                    raise ValueError("input_ids must be provided if start_layer=0 and hidden_states is None")
                hidden_states = self.embed_tokens(input_ids)
        else:
            if hidden_states is None:
                raise ValueError(f"hidden_states must be provided if start_layer={start_layer} > 0")
        
        if end_layer is None:
            end_layer = len(self.layers)
            
        # 顺序执行各层
        for i in range(start_layer, end_layer):
            layer = self.layers[i]
            hidden_states = layer(hidden_states, position_ids, kv_cache, self.rotary_emb)
            
        # 只有在运行到模型尾部时才应用最终的 RMSNorm
            
        # 只有在运行到模型尾部时才应用最终的 RMSNorm
        if end_layer == len(self.layers):
            hidden_states = self.norm(hidden_states)
            
        return hidden_states

class CleanQwen3ForCausalLM(nn.Module):
    """
    因果语言建模的包装器（模型 + LM 头）。
    """
    def __init__(self, config):
        super().__init__()
        self.model = CleanQwen3Model(config)
        self.lm_head = nn.Linear(config['hidden_size'], config['vocab_size'], bias=False)
        
    def forward(self, input_ids=None, position_ids=None, kv_cache=None, hidden_states=None, start_layer=0, end_layer=None):
        """
        委托给 CleanQwen3Model 的前向过程。
        如果运行到最后（end_layer=None 或最后一层），则接着应用 LM 头。
        否则直接返回隐藏态。
        """
        hidden_states = self.model(input_ids, 
                                 position_ids, 
                                 kv_cache, 
                                 hidden_states=hidden_states, 
                                 start_layer=start_layer, 
                                 end_layer=end_layer)
        
        # 只有在运行到末尾时才应用 LM 头
        if end_layer is None or end_layer == len(self.model.layers):
            logits = self.lm_head(hidden_states)
            return logits
        else:
            return hidden_states
