import torch
from transformers.cache_utils import DynamicCache

class SafeDynamicCache(DynamicCache):
    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        # Fix 3D shapes (batch, heads, dim) -> (batch, heads, 1, dim)
        if key_states.dim() == 3:
            key_states = key_states.unsqueeze(2)
        if value_states.dim() == 3:
            value_states = value_states.unsqueeze(2)
            
        return super().update(key_states, value_states, layer_idx, cache_kwargs)

class ShadowKV(SafeDynamicCache):
    """
    A non-destructive KV cache wrapper for speculative execution.
    It reads history from the main cache but writes new tokens to a local buffer.
    """
    def __init__(self, main_cache: DynamicCache, start_layer=0, end_layer=None):
        super().__init__()
        self.main_cache = main_cache
        self.local_cache = {} # Stores {layer_idx: (key, value)} for the new token
        self.start_layer = start_layer
        # Fix: use layers instead of key_cache
        self.end_layer = end_layer if end_layer is not None else len(main_cache.layers)
        
        # Copy metadata
        if hasattr(main_cache, '_seen_tokens'):
            self._seen_tokens = main_cache._seen_tokens
        else:
            self._seen_tokens = 0

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        # Fix 3D shapes
        if key_states.dim() == 3:
            key_states = key_states.unsqueeze(2)
        if value_states.dim() == 3:
            value_states = value_states.unsqueeze(2)

        # Stream B only runs shallow layers.
        # We need to return the full sequence (History + New) for attention computation.
        
        # 1. Get History from Main Cache
        if layer_idx < len(self.main_cache.layers):
            history_k = self.main_cache.layers[layer_idx].keys
            history_v = self.main_cache.layers[layer_idx].values
            
            # 2. Concatenate with New States
            # key_states: [batch, heads, 1, dim] (usually)
            new_k = torch.cat([history_k, key_states], dim=-2)
            new_v = torch.cat([history_v, value_states], dim=-2)
        else:
            # Should not happen if main cache is initialized, but handle just in case
            new_k = key_states
            new_v = value_states

        # 3. Store in Local Cache (only the new part? No, store full for simplicity in merge, 
        # or store full to return to layer. Layer expects full KV to compute attention)
        # We store the FULL tensor in local_cache to return it.
        # But for merging, we only need the new part. 
        # Actually, DynamicCache implementation replaces the entry.
        self.local_cache[layer_idx] = (new_k, new_v)
        
        return new_k, new_v

    def get_seq_length(self, layer_idx=0):
        # The sequence length is History + 1 (Current Draft)
        return self.main_cache.get_seq_length(layer_idx) + 1

    def merge_to_main(self):
        """
        Commit the shadow updates to the main cache.
        """
        for layer_idx, (k, v) in self.local_cache.items():
            # DynamicCache is a list of tensors. We can just replace the tensor.
            if layer_idx < len(self.main_cache.layers):
                # Fix: update DynamicLayer keys/values
                # We assume keys/values are attributes we can overwrite
                self.main_cache.layers[layer_idx].keys = k
                self.main_cache.layers[layer_idx].values = v
            else:
                # If main cache didn't have this layer yet, we can't easily append DynamicLayer
                # But prefill should have created all layers.
                pass
        
        # Update seen tokens
        if hasattr(self.main_cache, '_seen_tokens'):
            self.main_cache._seen_tokens += 1
