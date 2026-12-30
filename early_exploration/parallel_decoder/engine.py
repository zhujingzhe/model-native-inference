import torch
import time
from transformers import AutoModelForCausalLM, AutoTokenizer
from .shadow_cache import ShadowKV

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
        start_layer_idx = 0 
        
        step = 0
        parallel_hits = 0
        
        t0 = time.time()
        
        while step < max_new_tokens:
            # Prepare Position IDs
            position_ids = torch.tensor([[seq_len]], device=self.device)
            
            # Rotary Embeddings (Compute once for all layers)
            rotary_pos_emb = self._get_rotary_embedding(curr_hidden, position_ids)
            
            # =================================================
            # Serial Phase (Start Layer -> Exit Layer)
            # =================================================
            exit_triggered = False
            draft_token_id = None
            exit_hidden_state = None
            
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
                    if i == self.exit_layer:
                        is_exit, t_id, prob = self._early_exit_check(curr_hidden)
                        if is_exit:
                            exit_triggered = True
                            draft_token_id = t_id
                            exit_hidden_state = curr_hidden
            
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
                    generated_ids.append(true_token_id)
                    parallel_hits += 1
                    
                    # Merge Shadow KV to Main KV
                    shadow_kv.merge_to_main()
                    
                    # Advance State
                    curr_hidden = stream_b_result['hidden']
                    start_layer_idx = self.exit_layer + 1
                    seq_len += 1 # T_i is done
                    
                else:
                    # MISS
                    generated_ids.append(true_token_id)
                    
                    # Reset State
                    curr_input = torch.tensor([[true_token_id]], device=self.device)
                    with torch.no_grad():
                        curr_hidden = self.embed_tokens(curr_input)
                    
                    start_layer_idx = 0
                    seq_len += 1
            
            else:
                # No Early Exit (or we resumed from after Exit Layer)
                # Run remaining layers serially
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
