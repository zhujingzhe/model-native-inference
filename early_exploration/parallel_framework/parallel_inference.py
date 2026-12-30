import torch
import time
import copy
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
import transformers.models.qwen3.modeling_qwen3 as qwen3_modeling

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

# Configuration
MODEL_PATH = "/data1/workspace/jingzhe/models/Qwen3-8B"
EXIT_THRESHOLD = 0.99
MAX_NEW_TOKENS = 100
EXIT_LAYER = 28  # As per user suggestion/design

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

class ParallelInferenceEngine:
    def __init__(self, model_path, exit_layer=28, threshold=0.99):
        print(f"Loading model from {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True
        )
        self.model.eval()
        
        attn = self.model.model.layers[0].self_attn
        # print(f"DEBUG: Attn Head Dim: {attn.head_dim}")
        # print(f"DEBUG: Attn Num Heads: {attn.config.num_attention_heads}")
        
        self.exit_layer = exit_layer
        self.threshold = threshold
        self.device = self.model.device
        
        # Components
        self.layers = self.model.model.layers
        self.embed_tokens = self.model.model.embed_tokens
        self.norm = self.model.model.norm
        self.lm_head = self.model.lm_head
        self.rotary_emb = self.model.model.rotary_emb if hasattr(self.model.model, 'rotary_emb') else None
        
        # Streams
        self.stream_verify = torch.cuda.Stream()
        self.stream_draft = torch.cuda.Stream()

    def _get_rotary_embedding(self, hidden_states, position_ids):
        if self.rotary_emb is None:
            return None
        cos, sin = self.rotary_emb(hidden_states, position_ids)
        
        # Hack: Check if we need to slice for Qwen3 weirdness
        # If head_dim is 128 but we suspect q is 32?
        # We can't check q here.
        # But we can check cos shape.
        # cos is (1, 1, 128).
        
        # Let's try to return it as is first.
        # If it crashes, we can't catch it here.
        
        # But we can try to reshape cos/sin to match what we saw in error?
        # Error said q is 32.
        # So let's slice.
        # cos = cos[..., :32]
        # sin = sin[..., :32]
        
        return cos, sin

    def _early_exit_check(self, hidden_states):
        # Logit Lens
        # hidden_states: [batch, 1, dim]
        normed = self.norm(hidden_states)
        logits = self.lm_head(normed)
        probs = torch.softmax(logits[:, -1, :], dim=-1)
        top1_prob, top1_id = torch.max(probs, dim=-1)
        
        if top1_prob.item() > self.threshold:
            return True, top1_id.item(), top1_prob.item()
        return False, None, 0.0

    def generate(self, prompt, max_new_tokens=100):
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        
        # 1. Prefill (Warmup)
        # Run full model for prompt to populate KV cache
        with torch.no_grad():
            outputs = self.model(input_ids, use_cache=True)
        
        past_key_values = outputs.past_key_values
        next_token_logits = outputs.logits[:, -1, :]
        curr_token_id = torch.argmax(next_token_logits).item()
        
        generated_ids = [curr_token_id]
        print(f"Initial token: {self.tokenizer.decode([curr_token_id])}")
        
        # Prepare for loop
        curr_input = torch.tensor([[curr_token_id]], device=self.device)
        with torch.no_grad():
            curr_hidden = self.embed_tokens(curr_input)
            
        seq_len = input_ids.shape[1] # Length of history
        
        # Loop State
        # We need to track where we start computing for the current token.
        # Normally Layer 0. But if we hit a draft, we might start from Exit Layer + 1.
        start_layer_idx = 0 
        
        step = 0
        parallel_hits = 0
        
        t0 = time.time()
        
        while step < max_new_tokens:
            # Prepare Position IDs
            # If start_layer_idx > 0, it means we are resuming a token that was partially drafted.
            # The seq_len is already incremented for this token?
            # Let's trace carefully.
            
            # Case Normal: We are at start of T_i. History has T_0...T_{i-1}. seq_len = i.
            # We compute T_i.
            
            # Case Resume: We are at middle of T_i. History has T_0...T_{i-1}. 
            # But we also have T_i's shallow KV in main cache (merged from shadow).
            # So seq_len should be i.
            
            # Position ID for T_i is always `seq_len`.
            position_ids = torch.tensor([[seq_len]], device=self.device)
            
            # Rotary Embeddings (Compute once for all layers)
            rotary_pos_emb = self._get_rotary_embedding(curr_hidden, position_ids)
            
            # =================================================
            # Serial Phase (Start Layer -> Exit Layer)
            # =================================================
            exit_triggered = False
            draft_token_id = None
            exit_hidden_state = None
            
            # If we are resuming (start_layer_idx > 0), we skip this loop partially or fully?
            # If start_layer_idx > Exit Layer, we skip this entirely.
            
            current_limit = self.exit_layer
            
            if start_layer_idx <= current_limit:
                for i in range(start_layer_idx, current_limit + 1):
                    layer = self.layers[i]
                    out = layer(
                        curr_hidden,
                        position_ids=position_ids,
                        past_key_values=past_key_values,
                        use_cache=True,
                        position_embeddings=rotary_pos_emb
                    )
                    
                    if isinstance(out, tuple):
                        curr_hidden = out[0]
                    else:
                        curr_hidden = out
                    
                    # Check Early Exit at the specific layer
                    
                    # Check Early Exit at the specific layer
                    if i == self.exit_layer:
                        is_exit, t_id, prob = self._early_exit_check(curr_hidden)
                        if is_exit:
                            exit_triggered = True
                            draft_token_id = t_id
                            exit_hidden_state = curr_hidden
                            # print(f"Early Exit Triggered at Step {step}: Token {t_id} ({prob:.4f})")
            
            # =================================================
            # Fork / Parallel Phase
            # =================================================
            if exit_triggered:
                # Stream A: Verify T_i (Layers Exit+1 -> End)
                # Stream B: Draft T_{i+1} (Layers 0 -> Exit)
                
                # Prepare Stream B Inputs
                draft_input_tensor = torch.tensor([[draft_token_id]], device=self.device)
                with torch.no_grad():
                    draft_embed = self.embed_tokens(draft_input_tensor)
                
                # Shadow KV for Stream B
                shadow_kv = ShadowKV(past_key_values)
                
                # Containers for results
                stream_a_result = {}
                stream_b_result = {}
                
                # --- Stream A (Verify) ---
                with torch.cuda.stream(self.stream_verify):
                    hidden_A = exit_hidden_state
                    for i in range(self.exit_layer + 1, len(self.layers)):
                        layer = self.layers[i]
                        out = layer(
                            hidden_A,
                            position_ids=position_ids,
                            past_key_values=past_key_values, # Write to Main KV
                            use_cache=True,
                            position_embeddings=rotary_pos_emb
                        )
                        hidden_A = out[0] if isinstance(out, tuple) else out
                    
                    normed_A = self.norm(hidden_A)
                    logits_A = self.lm_head(normed_A)
                    true_token_id = torch.argmax(logits_A[:, -1, :]).item()
                    stream_a_result['token_id'] = true_token_id
                
                # --- Stream B (Draft) ---
                with torch.cuda.stream(self.stream_draft):
                    # Next Token Position
                    pos_ids_draft = torch.tensor([[seq_len + 1]], device=self.device)
                    rotary_draft = self._get_rotary_embedding(draft_embed, pos_ids_draft)
                    
                    hidden_B = draft_embed
                    for i in range(0, self.exit_layer + 1):
                        layer = self.layers[i]
                        out = layer(
                            hidden_B,
                            position_ids=pos_ids_draft,
                            past_key_values=shadow_kv, # Write to Shadow KV
                            use_cache=True,
                            position_embeddings=rotary_draft
                        )
                        hidden_B = out[0] if isinstance(out, tuple) else out
                    stream_b_result['hidden'] = hidden_B
                
                # Sync
                torch.cuda.synchronize()
                
                # Verify
                true_token_id = stream_a_result['token_id']
                
                if true_token_id == draft_token_id:
                    # HIT
                    # print(f"HIT! Token: {self.tokenizer.decode([true_token_id])}")
                    generated_ids.append(true_token_id)
                    parallel_hits += 1
                    
                    # Merge Shadow KV to Main KV
                    shadow_kv.merge_to_main()
                    
                    # Advance State
                    # We have finished T_i.
                    # We have also finished T_{i+1} up to Exit Layer.
                    # Next loop should start computing T_{i+1} from Exit Layer + 1.
                    
                    curr_hidden = stream_b_result['hidden']
                    start_layer_idx = self.exit_layer + 1
                    seq_len += 1 # T_i is done
                    
                    # Note: The loop expects `curr_hidden` to be the input to `start_layer_idx`.
                    # Stream B output is output of `Exit Layer`.
                    # So it is the input to `Exit Layer + 1`. Correct.
                    
                else:
                    # MISS
                    # print(f"MISS. True: {self.tokenizer.decode([true_token_id])}, Draft: {self.tokenizer.decode([draft_token_id])}")
                    generated_ids.append(true_token_id)
                    
                    # Discard Shadow KV (Automatic, just don't merge)
                    
                    # Reset State
                    # We finished T_i.
                    # We need to start T_{i+1} from scratch (Layer 0).
                    
                    curr_input = torch.tensor([[true_token_id]], device=self.device)
                    with torch.no_grad():
                        curr_hidden = self.embed_tokens(curr_input)
                    
                    start_layer_idx = 0
                    seq_len += 1
            
            else:
                # No Early Exit (or we resumed from after Exit Layer)
                # Run remaining layers serially
                start = max(start_layer_idx, self.exit_layer + 1) if start_layer_idx > self.exit_layer else self.exit_layer + 1
                # If we started from 0 and didn't exit, we continue from Exit+1.
                # If we resumed from Exit+1, we continue from Exit+1.
                
                # Correct logic:
                # The previous loop ran `range(start_layer_idx, current_limit + 1)`.
                # So we need to run `range(current_limit + 1, len(self.layers))`.
                # But if start_layer_idx > current_limit (Resume case), the previous loop didn't run.
                # So we need to run `range(start_layer_idx, len(self.layers))`.
                
                resume_point = max(start_layer_idx, self.exit_layer + 1)
                
                for i in range(resume_point, len(self.layers)):
                    layer = self.layers[i]
                    out = layer(
                        curr_hidden,
                        position_ids=position_ids,
                        past_key_values=past_key_values,
                        use_cache=True,
                        position_embeddings=rotary_pos_emb
                    )
                    curr_hidden = out[0] if isinstance(out, tuple) else out
                
                normed = self.norm(curr_hidden)
                logits = self.lm_head(normed)
                final_token_id = torch.argmax(logits[:, -1, :]).item()
                
                generated_ids.append(final_token_id)
                # print(f"Normal: {self.tokenizer.decode([final_token_id])}")
                
                # Prepare next token
                curr_input = torch.tensor([[final_token_id]], device=self.device)
                with torch.no_grad():
                    curr_hidden = self.embed_tokens(curr_input)
                
                start_layer_idx = 0
                seq_len += 1

            step += 1
            if generated_ids[-1] == self.tokenizer.eos_token_id:
                break
        
        t1 = time.time()
        print("="*60)
        print(f"Output: {self.tokenizer.decode(generated_ids)}")
        print(f"Total Time: {t1-t0:.2f}s")
        print(f"Tokens Generated: {len(generated_ids)}")
        print(f"Speed: {len(generated_ids)/(t1-t0):.2f} tokens/s")
        print(f"Parallel Hits: {parallel_hits}")

if __name__ == "__main__":
    engine = ParallelInferenceEngine(MODEL_PATH, exit_layer=EXIT_LAYER, threshold=EXIT_THRESHOLD)
    engine.generate("请解释一下量子纠缠的基本原理，并给出一个通俗易懂的例子。")
