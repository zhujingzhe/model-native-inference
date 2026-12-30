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
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        return self.weight * hidden_states.to(input_dtype)

class Qwen3RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=40960, base=1000000):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        
        # Precompute cos/sin
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float().to("cuda") / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        
        # Cache for cos/sin
        self._set_cos_sin_cache(max_position_embeddings)

    def _set_cos_sin_cache(self, seq_len):
        self.max_seq_len_cached = seq_len
        t = torch.arange(self.max_seq_len_cached, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        # Different from Llama, Qwen might use different concatenation? 
        # Standard RoPE: cat(t, t) is usually for rotate_half implementation
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().to(torch.bfloat16), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(torch.bfloat16), persistent=False)

    def forward(self, x, position_ids):
        # x: [batch, heads, seq_len, head_dim]
        # position_ids: [batch, seq_len]
        
        # Simple lookup
        # We assume batch_size=1 for inference usually, but let's be generic
        # cos/sin: [max_seq, dim]
        
        # Select based on position_ids
        # Flatten position_ids to select
        # [batch, seq] -> [batch*seq]
        
        # For inference, we usually have 1 token, so position_ids is [1, 1]
        
        cos = self.cos_cached[position_ids].unsqueeze(1) # [batch, 1, seq, dim]
        sin = self.sin_cached[position_ids].unsqueeze(1)
        
        return cos, sin

def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin):
    # q, k: [batch, heads, seq, dim]
    # cos, sin: [batch, 1, seq, dim]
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
        self.act_fn = F.silu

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
        
        # Qwen3 has Q-Norm and K-Norm?
        # Based on previous debug output: "query_states = self.q_norm(self.q_proj(hidden_states)...)"
        # Yes, Qwen3 uses RMSNorm on Q and K.
        # Wait, the error says tensor a (4096) must match tensor b (128).
        # 4096 is num_heads * head_dim (32 * 128).
        # 128 is head_dim.
        # Does Qwen3 apply Norm per head?
        # Let's check the debug output from before:
        # DEBUG: q_norm input shape: torch.Size([1, 15, 32, 128])
        # DEBUG: q_norm output shape: torch.Size([1, 15, 32, 128])
        # This implies the norm is applied on the last dimension (128).
        # So Q-Norm is [head_dim], shared across heads? Or [num_heads, head_dim]?
        # If it's RMSNorm, it usually normalizes the last dim.
        # If input is [batch, seq, heads, dim], and we want to normalize dim.
        # The weight shape should be [dim] if shared, or [heads, dim] if not.
        # But HF implementation usually defines it as `RMSNorm(head_dim)`.
        # Let's try changing to head_dim.
        
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=1e-6)

    def forward(self, hidden_states, position_ids, kv_cache=None, rotary_emb=None):
        # hidden_states: [batch, seq_len, hidden_size]
        batch_size, seq_len, _ = hidden_states.shape
        
        # 1. Projections
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        
        # 2. Reshape for Norm [batch, seq, heads*dim] -> [batch, seq, heads, dim] ?
        # Wait, Norm is applied on the full head dimension usually?
        # Debug output showed: q_norm input shape: torch.Size([1, 15, 32, 128])
        # So we reshape BEFORE norm.
        
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = k.view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        v = v.view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        
        # 3. Apply Norm
        q = self.q_norm(q)
        k = self.k_norm(k)
        
        # 4. Transpose for Attention: [batch, heads, seq, dim]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # 5. RoPE
        if rotary_emb is not None:
            cos, sin = rotary_emb(v, position_ids) # v is just for shape/device
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            
        # 6. KV Cache Update
        if kv_cache is not None:
            k, v = kv_cache.update(k, v, self.layer_idx, position_ids)
            
        # 7. GQA: Repeat KV heads if needed
        # FlashAttention supports GQA natively, but scaled_dot_product_attention might need expansion
        # if we don't use the flash_attn library directly.
        # PyTorch 2.0 SDPA supports GQA if inputs are broadcastable? 
        # Usually [batch, num_heads, seq, dim] vs [batch, kv_heads, seq, dim]
        # If num_heads != kv_heads, we might need to repeat.
        
        if self.num_kv_groups > 1:
            # Expand K, V to match Q heads
            # k: [batch, kv_heads, seq, dim] -> [batch, kv_heads, groups, seq, dim] -> [batch, heads, seq, dim]
            k = k[:, :, None, :, :].expand(batch_size, self.num_kv_heads, self.num_kv_groups, k.shape[-2], self.head_dim).reshape(batch_size, self.num_heads, k.shape[-2], self.head_dim)
            v = v[:, :, None, :, :].expand(batch_size, self.num_kv_heads, self.num_kv_groups, v.shape[-2], self.head_dim).reshape(batch_size, self.num_heads, v.shape[-2], self.head_dim)
            
        # 8. Attention
        # Causal Mask is handled by SDPA automatically if is_causal=True?
        # For inference with cache, we are attending to all past tokens.
        # q is [batch, heads, 1, dim], k is [batch, heads, seq_len_total, dim]
        # We don't need a causal mask because we attend to everything available.
        
        # Fix: For prefill (q.shape[2] > 1), we NEED causal mask.
        # For decode (q.shape[2] == 1), we attend to all past, so is_causal=False.
        is_causal = q.shape[2] > 1
        attn_output = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        
        # 9. Output Projection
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
        # Attention Block
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, position_ids, kv_cache, rotary_emb)
        hidden_states = residual + hidden_states
        
        # MLP Block
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        
        return hidden_states

class CleanQwen3Model(nn.Module):
    """
    A clean, manual implementation of Qwen3 Model to support fine-grained control
    over execution (e.g., segmented execution for parallel inference).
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
        Forward pass with support for segmented execution.
        
        Args:
            input_ids: [batch, seq_len] (Required if start_layer=0)
            position_ids: [batch, seq_len]
            kv_cache: StaticKVCache instance
            hidden_states: [batch, seq_len, hidden_size] (Required if start_layer > 0)
            start_layer: Layer index to start computation from (inclusive).
            end_layer: Layer index to stop computation at (exclusive). If None, runs to end.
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
            
        # Execute layers sequentially
        for i in range(start_layer, end_layer):
            layer = self.layers[i]
            hidden_states = layer(hidden_states, position_ids, kv_cache, self.rotary_emb)
            
        # Only apply final norm if we reached the end of the model
        if end_layer == len(self.layers):
            hidden_states = self.norm(hidden_states)
            
        return hidden_states

class CleanQwen3ForCausalLM(nn.Module):
    """
    Wrapper for Causal Language Modeling (Model + LM Head).
    """
    def __init__(self, config):
        super().__init__()
        self.model = CleanQwen3Model(config)
        self.lm_head = nn.Linear(config['hidden_size'], config['vocab_size'], bias=False)
        
    def forward(self, input_ids=None, position_ids=None, kv_cache=None, hidden_states=None, start_layer=0, end_layer=None):
        """
        Forward pass that delegates to CleanQwen3Model.
        If running to the end (end_layer=None or last layer), applies LM Head.
        Otherwise, returns hidden states.
        """
        hidden_states = self.model(input_ids, position_ids, kv_cache, 
                                 hidden_states=hidden_states, 
                                 start_layer=start_layer, 
                                 end_layer=end_layer)
        
        # Only apply LM Head if we reached the end
        if end_layer is None or end_layer == len(self.model.layers):
            logits = self.lm_head(hidden_states)
            return logits
        else:
            return hidden_states
