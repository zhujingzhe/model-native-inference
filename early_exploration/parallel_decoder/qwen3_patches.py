import torch
from transformers.cache_utils import DynamicCache
import transformers.models.qwen3.modeling_qwen3 as qwen3_modeling

def apply_patches():
    # Monkey patch DynamicCache.update to handle 3D inputs from Qwen3
    original_cache_update = DynamicCache.update
    def safe_cache_update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        # Fix 3D shapes
        if key_states.dim() == 3:
            key_states = key_states.unsqueeze(2)
        if value_states.dim() == 3:
            value_states = value_states.unsqueeze(2)

        # Fix Transpose (Heads vs Dim)
        # Check for [batch, 128, seq, 8] and convert to [batch, 8, seq, 128]
        if key_states.shape[1] == 128 and key_states.shape[3] == 8:
             key_states = key_states.transpose(1, 3).contiguous()
        
        if value_states.shape[1] == 128 and value_states.shape[3] == 8:
             value_states = value_states.transpose(1, 3).contiguous()

        return original_cache_update(self, key_states, value_states, layer_idx, cache_kwargs)

    DynamicCache.update = safe_cache_update

    # Monkey Patch to debug shapes
    original_apply_rotary = qwen3_modeling.apply_rotary_pos_emb

    def debug_apply_rotary(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
        # Fix 3D inputs
        if q.dim() == 3: q = q.unsqueeze(2)
        if k.dim() == 3: k = k.unsqueeze(2)
        
        # Fix Transpose (Heads vs Dim)
        # Target dim is 128 (from cos shape)
        target_dim = cos.shape[-1]
        
        if q.shape[-1] != target_dim and q.shape[1] == target_dim:
            # print(f"DEBUG: Fixing q transpose: {q.shape} -> ", end="")
            q = q.transpose(1, 3).contiguous()
            # print(f"{q.shape}")
            
        if k.shape[-1] != target_dim and k.shape[1] == target_dim:
            # print(f"DEBUG: Fixing k transpose: {k.shape} -> ", end="")
            k = k.transpose(1, 3).contiguous()
            # print(f"{k.shape}")

        # Re-implementation of apply_rotary_pos_emb to handle shape mismatches
        
        def rotate_half(x):
            x1 = x[..., : x.shape[-1] // 2]
            x2 = x[..., x.shape[-1] // 2 :]
            return torch.cat((-x2, x1), dim=-1)

        # Handle q
        cos_q = cos
        sin_q = sin
        if q.shape[-1] != cos.shape[-1]:
            # print(f"DEBUG: Slicing cos/sin for q: {cos.shape} -> {q.shape[-1]}")
            cos_q = cos[..., :q.shape[-1]]
            sin_q = sin[..., :q.shape[-1]]

        # Handle k
        cos_k = cos
        sin_k = sin
        if k.shape[-1] != cos.shape[-1]:
            # print(f"DEBUG: Slicing cos/sin for k: {cos.shape} -> {k.shape[-1]}")
            cos_k = cos[..., :k.shape[-1]]
            sin_k = sin[..., :k.shape[-1]]

        # print(f"DEBUG: k shape before rotary: {k.shape}")
        q_embed = (q * cos_q) + (rotate_half(q) * sin_q)
        k_embed = (k * cos_k) + (rotate_half(k) * sin_k)
        # print(f"DEBUG: k shape after rotary: {k_embed.shape}")
        
        return q_embed, k_embed

    qwen3_modeling.apply_rotary_pos_emb = debug_apply_rotary
