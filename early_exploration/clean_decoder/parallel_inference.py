import torch
import time
from clean_model import CleanQwen3ForCausalLM
from clean_cache import StaticKVCache, ShadowKVCache

class ParallelInference:
    """
    Parallel Early-Exit Inference Framework.
    
    Uses two CUDA streams to overlap:
    - Stream A: Verification of Token T_i (Deep Layers)
    - Stream B: Speculative Drafting of Token T_{i+1} (Shallow Layers)
    """
    def __init__(self, 
                 model: CleanQwen3ForCausalLM, 
                 tokenizer, 
                 start_check_layer: int = 24, 
                 threshold: float = 0.85, 
                 device: str = "cuda:1"):
        
        self.model = model
        self.tokenizer = tokenizer
        self.start_check_layer = start_check_layer
        self.threshold = threshold
        self.device = device
        
        # Streams
        self.stream_a = torch.cuda.Stream(device=device)
        self.stream_b = torch.cuda.Stream(device=device)
        
        # Caches
        # Initialized in generate()
        self.main_cache = None
        self.shadow_cache = None
        
    def _probe(self, hidden_states):
        """
        Logit Lens: Apply LM Head to intermediate hidden states.
        Returns: (token_id_tensor, max_prob_tensor)
        """
        # hidden_states: [batch, 1, dim]
        logits = self.model.lm_head(hidden_states)
        probs = torch.softmax(logits, dim=-1)
        max_prob, token_id = torch.max(probs, dim=-1)
        return token_id, max_prob

    def generate(self, prompt, max_new_tokens=20):
        """
        Generate text using Parallel Early-Exit Inference.
        """
        # 1. Setup
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        seq_len = input_ids.shape[1]
        
        # Initialize Caches
        self.main_cache = StaticKVCache(
            max_batch_size=1,
            max_seq_len=1024,
            n_layers=self.model.model.config['num_hidden_layers'],
            n_kv_heads=self.model.model.config['num_key_value_heads'],
            head_dim=self.model.model.config['head_dim'],
            dtype=self.model.model.embed_tokens.weight.dtype,
            device=self.device
        )
        self.shadow_cache = ShadowKVCache(self.main_cache)
        
        # 2. Prefill (Serial)
        print("Running Prefill...")
        position_ids = torch.arange(seq_len, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(input_ids, position_ids, self.main_cache)
            
        next_token_id = torch.argmax(logits[:, -1, :]).item()
        print(f"Prefill Done. Next Token: {self.tokenizer.decode([next_token_id])}")
        
        generated_ids = [next_token_id]
        curr_token_id = next_token_id
        
        # State for Parallel Loop
        # If draft_success is True, we have:
        # - draft_hidden_states: Hidden states of T_{i+1} at ExitLayer
        # - draft_token_id: Predicted T_{i+1}
        draft_success = False
        draft_hidden_states = None
        draft_token_id = None
        self.current_exit_layer = self.start_check_layer # Default start
        
        # Stats
        hits = 0
        misses = 0
        serial_steps = 0
        
        # Timing Stats
        self.timings = {
            "serial_phase": 0.0,
            "pipeline_submit": 0.0,
            "pipeline_probe": 0.0,
            "pipeline_check": 0.0,
            "stream_b_launch": 0.0,
            "finalize": 0.0,
            "total_loop": 0.0
        }
        
        # 3. Decode Loop
        loop_start = time.perf_counter()
        print(f"DEBUG: Starting loop with max_new_tokens={max_new_tokens}")
        for step in range(max_new_tokens):
            # print(f"DEBUG: Loop Step {step}")
            step_start = time.perf_counter()
            current_pos = seq_len + step
            # print(f"DEBUG: Step {step}, Pos {current_pos}, DraftSuccess={draft_success}")
            # Keep position_ids on CPU to avoid synchronization in kv_cache.update
            position_ids = torch.tensor([[current_pos]], device="cpu")
            
            if draft_success:
                # --- PARALLEL MODE ---
                # We have a draft for T_{i}
                # `draft_hidden_states` is at `self.current_exit_layer`
                
                # Setup Inputs
                stream_b_input = torch.tensor([[draft_token_id]], device=self.device)
                # Keep position_ids on CPU
                stream_b_pos = torch.tensor([[current_pos + 1]], device="cpu")
                
                # Stream A: Verify T_{i} (current_exit_layer -> End)
                with torch.cuda.stream(self.stream_a):
                    final_logits = self.model(
                        input_ids=None,
                        position_ids=position_ids,
                        kv_cache=self.main_cache,
                        hidden_states=draft_hidden_states,
                        start_layer=self.current_exit_layer,
                        end_layer=None
                    )
                    true_token_tensor = torch.argmax(final_logits[:, -1, :], dim=-1)
                
                # Stream B: Draft T_{i+1} (0 -> start_check_layer)
                with torch.cuda.stream(self.stream_b):
                    next_hidden = self.model(
                        input_ids=stream_b_input,
                        position_ids=stream_b_pos,
                        kv_cache=self.shadow_cache,
                        start_layer=0,
                        end_layer=self.start_check_layer
                    )
                    next_draft_token_tensor, next_prob = self._probe(next_hidden)
                
                # Join
                torch.cuda.synchronize()
                
                true_token = true_token_tensor.item()
                next_draft_token = next_draft_token_tensor.item()
                next_confidence = next_prob.item()
                
                # Verify
                if true_token == draft_token_id:
                    # HIT
                    hits += 1
                    generated_ids.append(true_token)
                    curr_token_id = true_token
                    self.shadow_cache.merge_to_main(stream_b_pos)
                    
                    # Check if we can continue Parallel
                    if next_confidence > self.threshold:
                        draft_success = True
                        draft_hidden_states = next_hidden
                        draft_token_id = next_draft_token
                        self.current_exit_layer = self.start_check_layer
                    else:
                        draft_success = False
                else:
                    # MISS
                    misses += 1
                    generated_ids.append(true_token)
                    curr_token_id = true_token
                    self.shadow_cache.clear()
                    draft_success = False
                    
            else:
                # --- SERIAL MODE ---
                serial_steps += 1
                
                # Input
                curr_input = torch.tensor([[curr_token_id]], device=self.device)
                
                # 1. Run up to start_check_layer
                t_s = time.perf_counter()
                with torch.no_grad():
                    hidden = self.model(
                        input_ids=curr_input,
                        position_ids=position_ids,
                        kv_cache=self.main_cache,
                        start_layer=0,
                        end_layer=self.start_check_layer
                    )
                self.timings["serial_phase"] += time.perf_counter() - t_s
                
                # 2. Pipelined Layer-wise Check Loop
                # Goal: Submit Layer K+1 before waiting for Probe K check.
                exit_found = False
                final_logits = None
                
                # Prime the pipeline: Run first check layer
                current_layer = self.start_check_layer
                t_sub = time.perf_counter()
                with torch.no_grad():
                    hidden = self.model(
                        input_ids=None,
                        position_ids=position_ids,
                        kv_cache=self.main_cache,
                        hidden_states=hidden,
                        start_layer=current_layer,
                        end_layer=current_layer + 1
                    )
                self.timings["pipeline_submit"] += time.perf_counter() - t_sub
                
                # Probe first layer
                t_probe = time.perf_counter()
                prev_draft_token_tensor, prev_prob_tensor = self._probe(hidden)
                self.timings["pipeline_probe"] += time.perf_counter() - t_probe
                
                # Loop through remaining layers
                # We iterate from start+1 to end.
                # In each iteration `i`, we submit Layer `i`, then check Probe `i-1`.
                for layer_idx in range(self.start_check_layer + 1, self.model.model.config['num_hidden_layers']):
                    # 1. Submit Next Layer (layer_idx)
                    # This queues computation on GPU.
                    t_sub = time.perf_counter()
                    with torch.no_grad():
                        # IMPORTANT: We must ensure CleanQwen3ForCausalLM.forward does NOT apply LM Head
                        # because we are running layer by layer.
                        # We pass end_layer=layer_idx+1, which is < num_layers (36)
                        # So it returns hidden_states.
                        next_hidden = self.model(
                            input_ids=None,
                            position_ids=position_ids,
                            kv_cache=self.main_cache,
                            hidden_states=hidden,
                            start_layer=layer_idx,
                            end_layer=layer_idx + 1
                        )
                    self.timings["pipeline_submit"] += time.perf_counter() - t_sub
                    
                    # Queue Probe for Next Layer (if we haven't exited yet)
                    if not exit_found:
                        t_probe = time.perf_counter()
                        next_draft_token_tensor, next_prob_tensor = self._probe(next_hidden)
                        self.timings["pipeline_probe"] += time.perf_counter() - t_probe
                    
                    # 2. Check Previous Layer (layer_idx - 1)
                    # This might block CPU, but GPU is busy executing `next_hidden` above.
                    if not exit_found:
                        t_check = time.perf_counter()
                        confidence = prev_prob_tensor.item() # Sync point
                        self.timings["pipeline_check"] += time.perf_counter() - t_check
                        
                        if confidence > self.threshold:
                            # High Confidence at `layer_idx - 1`
                            # Launch Stream B (Drafting T_{i+1})
                            
                            draft_token = prev_draft_token_tensor.item()
                            
                            # Fork Logic
                            stream_b_input = torch.tensor([[draft_token]], device=self.device)
                            # Keep position_ids on CPU
                            stream_b_pos = torch.tensor([[current_pos + 1]], device="cpu")
                            
                            # Stream B: Draft T_{i+1} (0 -> start_check_layer)
                            t_launch = time.perf_counter()
                            with torch.cuda.stream(self.stream_b):
                                next_draft_hidden = self.model(
                                    input_ids=stream_b_input,
                                    position_ids=stream_b_pos,
                                    kv_cache=self.shadow_cache,
                                    start_layer=0,
                                    end_layer=self.start_check_layer
                                )
                                next_draft_token_tensor_b, next_prob_b = self._probe(next_draft_hidden)
                            self.timings["stream_b_launch"] += time.perf_counter() - t_launch
                            
                            # Mark as found, but continue loop to finish T_i verification (Stream A)
                            exit_found = True
                            # We don't break here because we need to finish T_i layers!
                            # But we stop probing.
                    
                    # Move pointers
                    hidden = next_hidden
                    if not exit_found:
                        prev_draft_token_tensor = next_draft_token_tensor
                        prev_prob_tensor = next_prob_tensor

                # End of Loop. `hidden` is now at the last layer output (before Norm).
                # The loop runs up to num_layers-1.
                # So hidden is output of layer 35 (0-indexed).
                
                # 3. Finalize
                t_fin = time.perf_counter()
                if exit_found:
                    # We launched Stream B.
                    # Stream A (Verification) has finished running all layers (in the loop).
                    # We just need to get the final token from Stream A.
                    
                    # Apply Norm/Head to final hidden state of Stream A
                    with torch.no_grad():
                        # Ensure hidden is [batch, 1, hidden_size]
                        # If hidden is logits (vocab_size), it means something went wrong.
                        # But here hidden comes from the loop.
                        
                        # Debug: Check shape
                        # print(f"Final hidden shape: {hidden.shape}")
                        
                        # CleanQwen3ForCausalLM.forward applies Norm if end_layer is None or last
                        # But we are calling model.model.norm manually here.
                        # Wait, if the loop finished at layer 35, `hidden` is output of layer 35.
                        # CleanQwen3Model.forward applies norm if end_layer == len(layers).
                        # In the loop, we called with end_layer=layer_idx+1.
                        # Last iteration: layer_idx=35. end_layer=36.
                        # CleanQwen3Model.forward(..., end_layer=36) WILL apply norm!
                        # So `hidden` is ALREADY normalized if the loop finished!
                        
                        # Let's check CleanQwen3Model.forward logic again.
                        # if end_layer == len(self.layers): hidden_states = self.norm(hidden_states)
                        
                        # In the loop:
                        # for layer_idx in range(29, 36):
                        #   next_hidden = model(..., end_layer=layer_idx+1)
                        # Last iter: layer_idx=35. end_layer=36.
                        # So next_hidden IS normalized.
                        
                        # AND CleanQwen3ForCausalLM.forward:
                        # if end_layer == len(self.model.layers): return logits
                        # else: return hidden_states
                        
                        # So if we called model(..., end_layer=36), it returned LOGITS!
                        # Ah! That's why shape mismatch.
                        # `hidden` became logits in the last iteration of the loop.
                        
                        pass

                    # If hidden is already logits (from last iteration of loop)
                    if hidden.shape[-1] == self.model.model.config['vocab_size']:
                        logits = hidden
                    else:
                        # This should not happen if loop finished
                        hidden = self.model.model.norm(hidden)
                        logits = self.model.lm_head(hidden)
                        
                    true_token = torch.argmax(logits[:, -1, :]).item()
                    
                    # Wait for Stream B
                    torch.cuda.synchronize()
                    
                    next_draft_token = next_draft_token_tensor_b.item()
                    next_confidence = next_prob_b.item()
                    
                    # Verify
                    if true_token == draft_token:
                        # HIT
                        hits += 1
                        generated_ids.append(true_token)
                        curr_token_id = true_token
                        self.shadow_cache.merge_to_main(stream_b_pos)
                        
                        if next_confidence > self.threshold:
                            draft_success = True
                            draft_hidden_states = next_draft_hidden
                            draft_token_id = next_draft_token
                            self.current_exit_layer = self.start_check_layer
                        else:
                            draft_success = False
                    else:
                        # MISS
                        misses += 1
                        generated_ids.append(true_token)
                        curr_token_id = true_token
                        self.shadow_cache.clear()
                        draft_success = False
                        
                else:
                    # No exit found.
                    # Check the very last layer?
                    # The loop checked up to `num_layers - 2` (since we check `prev`).
                    # We need to check the last one (`num_layers - 1`)?
                    # Actually, if we reach the end, we just use the final output.
                    
                    with torch.no_grad():
                        # Same logic: hidden might be logits already
                        if hidden.shape[-1] == self.model.model.config['vocab_size']:
                            logits = hidden
                        else:
                            hidden = self.model.model.norm(hidden)
                            logits = self.model.lm_head(hidden)
                        
                    next_token = torch.argmax(logits[:, -1, :]).item()
                    generated_ids.append(next_token)
                    curr_token_id = next_token
                    draft_success = False
                self.timings["finalize"] += time.perf_counter() - t_fin
        
        self.timings["total_loop"] = time.perf_counter() - loop_start
        print(f"\nStats: Hits={hits}, Misses={misses}, Serial={serial_steps}")
        print("Timings:")
        for k, v in self.timings.items():
            print(f"  {k}: {v:.4f}s")
        return self.tokenizer.decode(generated_ids)

if __name__ == "__main__":
    # Test
    from clean_loader import load_hf_weights
    from transformers import AutoTokenizer
    
    MODEL_PATH = "/data1/workspace/jingzhe/models/Qwen3-8B"
    DEVICE = "cuda:1"
    DTYPE = torch.bfloat16
    
    print("Initializing Model...")
    config = {
        "vocab_size": 151936,
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_hidden_layers": 36,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000,
    }
    model = CleanQwen3ForCausalLM(config).to(DEVICE).to(DTYPE)
    load_hf_weights(model, MODEL_PATH)
    model.eval()
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    
    pi = ParallelInference(model, tokenizer, start_check_layer=28, threshold=0.8, device=DEVICE)
    
    prompt = "请解释一下量子纠缠的基本原理，并给出一个通俗易懂的例子。"
    print(f"Prompt: {prompt}")
    print(f"Max New Tokens: 30")
    
    t0 = time.time()
    output = pi.generate(prompt, max_new_tokens=30)
    t1 = time.time()
    
    print(f"\nOutput: {output}")
    print(f"Time: {t1-t0:.4f}s")
