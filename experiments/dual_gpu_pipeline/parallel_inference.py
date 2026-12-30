import torch
import time
import threading
import os
from clean_model import CleanQwen3ForCausalLM
from clean_cache import StaticKVCache

class CUDAGraphRunner:
    def __init__(self):
        self.graph = None
        self.input_ids = None
        self.position_ids = None
        self.output_hidden = None
        
    def capture(self, model, kv_cache, start_layer, end_layer, device, pool=None):
        self.input_ids = torch.zeros((1, 1), dtype=torch.long, device=device)
        self.position_ids = torch.zeros((1, 1), dtype=torch.long, device=device)
        
        # Warmup
        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                model(
                    input_ids=self.input_ids,
                    position_ids=self.position_ids,
                    kv_cache=kv_cache,
                    start_layer=start_layer,
                    end_layer=end_layer
                )
        torch.cuda.current_stream().wait_stream(s)
        
        # Capture
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool):
            self.output_hidden = model(
                input_ids=self.input_ids,
                position_ids=self.position_ids,
                kv_cache=kv_cache,
                start_layer=start_layer,
                end_layer=end_layer
            )
            
    def replay(self, input_ids, position_ids):
        self.input_ids.copy_(input_ids)
        self.position_ids.copy_(position_ids)
        self.graph.replay()
        return self.output_hidden

class ParallelInference:
    """
    并行早期退出推理框架。
    
    利用两条 CUDA 流进行重叠计算：
    - 流 A：验证 Token T_i（深层）
    - 流 B：推测 Token T_{i+1}（浅层）
    """
    def __init__(self, 
                 model: CleanQwen3ForCausalLM, 
                 tokenizer, 
                 start_check_layer: int = 24, 
                 stream_b_end_layer: int = 10,
                 threshold: float = 0.99, 
                 device: str = "cuda:2",
                 use_cuda_graph: bool = False,
                 debug_serial: bool = False,
                 verbose: bool = False): # 新增调试开关
        
        self.model = model
        self.tokenizer = tokenizer
        self.start_check_layer = start_check_layer
        self.stream_b_end_layer = stream_b_end_layer
        self.threshold = threshold
        self.device = device
        self.use_cuda_graph = use_cuda_graph
        self.debug_serial = debug_serial # 保存开关状态
        self.verbose = verbose

        if self.use_cuda_graph and self.start_check_layer != self.stream_b_end_layer:
            raise ValueError(
                "CUDA Graph mode currently reuses one partial-model graph for both "
                "the serial and draft paths, so START_CHECK_LAYER must equal "
                "STREAM_B_END_LAYER. Using different values silently skips layers."
            )
        
        # CUDA 流
        self.stream_a = torch.cuda.Stream(device=device)
        self.stream_b = torch.cuda.Stream(device=device)
        
        # KV 缓存 (预先分配，支持 CUDA Graph)
        self.main_cache = StaticKVCache(
            max_batch_size=1,
            max_seq_len=1024,
            n_layers=self.model.model.config['num_hidden_layers'],
            n_kv_heads=self.model.model.config['num_key_value_heads'],
            head_dim=self.model.model.config['head_dim'],
            dtype=self.model.model.embed_tokens.weight.dtype,
            device=self.device
        )
        
        # CUDA Graph Runner for Stream B
        self.graph_runner_b = CUDAGraphRunner()
        
    def _probe(self, hidden_states):
        """
        Logit Lens：对中间隐藏态应用 LM Head，用于估计 Logit。
        返回：(token_id_tensor, max_prob_tensor)
        """
        # hidden_states 的形状: [batch, 1, dim]
        hidden_states = self.model.model.norm(hidden_states)
        logits = self.model.lm_head(hidden_states)
        probs = torch.softmax(logits, dim=-1)
        max_prob, token_id = torch.max(probs, dim=-1)
        return token_id, max_prob

    def _finish_to_logits(self, hidden_states, position_ids, start_layer):
        """
        Finish the verifier path with the full model, returning final logits.
        """
        if hidden_states.shape[-1] == self.model.model.config['vocab_size']:
            return hidden_states

        return self.model(
            input_ids=None,
            position_ids=position_ids,
            kv_cache=self.main_cache,
            hidden_states=hidden_states,
            start_layer=start_layer,
            end_layer=None
        )

    def generate(self, prompt, max_new_tokens=20):
        """
        使用并行早期退出策略生成文本。
        """
        # 1. 初始化
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        seq_len = input_ids.shape[1]
        
        # 检查是否需要捕获 Graph (Lazy Capture)
        # 注意：Graph 捕获依赖于 kv_cache 实例，如果 kv_cache 重建了，Graph 必须重新捕获。
        # 这里 kv_cache 在 __init__ 创建且复用，所以只需捕获一次。
        if self.use_cuda_graph and self.graph_runner_b.graph is None:
            print("Capturing CUDA Graph for Stream B...", flush=True)
            # 在 Stream B 上捕获以确保安全? 
            # CUDAGraphRunner 内部使用侧流捕获，replay 时可在任意流。
            self.graph_runner_b.capture(
                self.model, 
                self.main_cache, 
                start_layer=0, 
                end_layer=self.stream_b_end_layer, 
                device=self.device
            )
            print("Graph Captured.", flush=True)
        
        # 2. 预填充阶段（串行）
        print("Running Prefill...")
        position_ids = torch.arange(seq_len, device=self.device).unsqueeze(0)
        with torch.inference_mode():
            logits = self.model(input_ids, position_ids, self.main_cache)
            
        next_token_id = torch.argmax(logits[:, -1, :]).item()
        print(f"Prefill Done. Next Token: {self.tokenizer.decode([next_token_id])}")
        
        generated_ids = [next_token_id]
        curr_token_id = next_token_id
        # 计时从此刻开始（不包含 prefill 阶段）
        loop_start = time.perf_counter()
        
        # 并行循环状态
        # 如果 draft_success 为 True，我们拥有：
        # - draft_hidden_states：T_{i+1} 在 ExitLayer 的隐藏态
        # - draft_token_id：预测的 T_{i+1}
        draft_success = False
        draft_hidden_states = None
        draft_token_id = None
        self.current_exit_layer = self.start_check_layer # 默认起始层
        
        # 统计数据
        hits = 0
        misses = 0
        serial_steps = 0
        
        # 计时统计
        self.timings = {
            "serial_phase": 0.0,
            "pipeline_submit": 0.0,
            "pipeline_probe": 0.0,
            "pipeline_check": 0.0,
            "stream_b_launch": 0.0,
            "finalize": 0.0,
            "total_loop": 0.0
        }
        
        # 3. 解码循环
        # print(f"DEBUG: Starting loop with max_new_tokens={max_new_tokens}")
        for step in range(max_new_tokens):
            # print(f"DEBUG: Step {step} start. draft_success={draft_success}")
            step_start = time.perf_counter()
            current_pos = seq_len + step
            # 可选调试输出：print(f"步骤 {step}, 位置 {current_pos}, DraftSuccess={draft_success}")
            # 将 position_ids 保留在 CPU，避免 kv_cache.update 的同步开销
            position_ids = torch.tensor([[current_pos]], device="cpu")
            
            if draft_success:
                # print("DEBUG: Entering Parallel Mode")
                # --- 并行模式 ---
                # 我们已经为 T_{i} 的后续 token 准备了草稿
                # `draft_hidden_states` 存储在 `self.current_exit_layer`
                
                # --- 并行模式 ---
                # 使用多线程来并行化 CPU Dispatch
                
                # 设置输入
                stream_b_input = torch.tensor([[draft_token_id]], device=self.device)
                stream_b_pos = torch.tensor([[current_pos + 1]], device="cpu")
                
                # 定义线程函数
                def run_stream_a():
                    with torch.cuda.stream(self.stream_a), torch.inference_mode():
                        pos_gpu = position_ids.to(self.device, non_blocking=True)
                        final_logits = self.model(
                            input_ids=None,
                            position_ids=pos_gpu,
                            kv_cache=self.main_cache,
                            hidden_states=draft_hidden_states,
                            start_layer=self.current_exit_layer,
                            end_layer=None
                        )
                        # 使用 nonlocal 或 self 存储结果
                        self._temp_true_token_tensor = torch.argmax(final_logits[:, -1, :], dim=-1)

                def run_stream_b():
                    with torch.cuda.stream(self.stream_b), torch.inference_mode():
                        if self.use_cuda_graph:
                            next_hidden = self.graph_runner_b.replay(stream_b_input, stream_b_pos)
                        else:
                            next_hidden = self.model(
                                input_ids=stream_b_input,
                                position_ids=stream_b_pos.to(self.device, non_blocking=True),
                                kv_cache=self.main_cache,
                                start_layer=0,
                                end_layer=self.stream_b_end_layer
                            )
                        # 存储结果
                        self._temp_next_draft_token_tensor, self._temp_next_prob = self._probe(next_hidden)
                        self._temp_next_hidden = next_hidden

                # 启动线程
                t_a = threading.Thread(target=run_stream_a)
                t_b = threading.Thread(target=run_stream_b)
                
                t_launch_start = time.perf_counter()
                t_a.start()
                if self.debug_serial:
                    t_a.join() # 强制串行：等 A 结束再启动 B
                
                t_b.start()
                
                if not self.debug_serial:
                    t_a.join()
                t_b.join()
                self.timings["stream_b_launch"] += time.perf_counter() - t_launch_start
                
                # 合流等待
                torch.cuda.synchronize()
                
                true_token_tensor = self._temp_true_token_tensor
                next_draft_token_tensor = self._temp_next_draft_token_tensor
                next_prob = self._temp_next_prob
                next_hidden = self._temp_next_hidden
                
                true_token = true_token_tensor.item()
                next_draft_token = next_draft_token_tensor.item()
                next_confidence = next_prob.item()
                
                # 校验
                if true_token == draft_token_id:
                    # 命中
                    hits += 1
                    generated_ids.append(true_token)
                    curr_token_id = true_token
                    
                    # 检查是否可以继续保持并行
                    if next_confidence > self.threshold:
                        draft_success = True
                        draft_hidden_states = next_hidden
                        draft_token_id = next_draft_token
                        self.current_exit_layer = self.stream_b_end_layer
                    else:
                        draft_success = False
                else:
                    # 未命中
                    misses += 1
                    generated_ids.append(true_token)
                    curr_token_id = true_token
                    draft_success = False
            else:
                # print("DEBUG: Entering Serial Mode")
                # --- 串行模式 ---
                serial_steps += 1
                
                # 输入部分
                curr_input = torch.tensor([[curr_token_id]], device=self.device)
                pos_gpu = position_ids.to(self.device, non_blocking=True)
                
                # 1. 运行到 start_check_layer
                # print(f"DEBUG: Running serial phase to layer {self.start_check_layer}")
                t_s = time.perf_counter()
                with torch.inference_mode():
                    # 使用 CUDA Graph Replay (复用 Stream B 的 Graph)
                    # 串行阶段也可以受益于 Graph 减少 Launch Overhead
                    if self.use_cuda_graph:
                        hidden = self.graph_runner_b.replay(curr_input, position_ids)
                    else:
                        hidden = self.model(
                            input_ids=curr_input,
                            position_ids=position_ids.to(self.device),
                            kv_cache=self.main_cache,
                            start_layer=0,
                            end_layer=self.start_check_layer
                        )
                    
                self.timings["serial_phase"] += time.perf_counter() - t_s
                
                # 2. 分层流水线检查循环（优化1：减少逐层调用，改为在若干探测层检查）
                # 为了减少 Python 循环和按层调用次数，只在少数几个探测层做 Logit Lens。
                exit_found = False
                final_logits = None

                num_layers = self.model.model.config['num_hidden_layers']
                # 选择若干探测层：从 start_check_layer 开始，每 2 层探测一次，直到倒数第二层
                probe_layers = list(range(self.start_check_layer, num_layers - 1, 2))
                # print(f"DEBUG: Probe layers: {probe_layers}")
                prev_layer = self.start_check_layer
                prev_draft_token_tensor = None
                prev_prob_tensor = None

                for layer_idx in probe_layers:
                    # 1. 将 hidden 从 prev_layer 运行到 layer_idx（含）
                    # print(f"DEBUG: Running from {prev_layer} to {layer_idx + 1}")
                    t_sub = time.perf_counter()
                    with torch.inference_mode():
                        hidden = self.model(
                            input_ids=None,
                            position_ids=pos_gpu,
                            kv_cache=self.main_cache,
                            hidden_states=hidden,
                            start_layer=prev_layer,
                            end_layer=layer_idx + 1
                        )
                    self.timings["pipeline_submit"] += time.perf_counter() - t_sub

                    # 2. 在 layer_idx 做 Probe
                    t_probe = time.perf_counter()
                    draft_token_tensor, prob_tensor = self._probe(hidden)
                    self.timings["pipeline_probe"] += time.perf_counter() - t_probe

                    # 3. 检查上一探测点的置信度（第一次没有上一点，跳过）
                    if prev_prob_tensor is not None and (not exit_found):
                        t_check = time.perf_counter()
                        confidence = prev_prob_tensor.item()
                        self.timings["pipeline_check"] += time.perf_counter() - t_check

                        if confidence > self.threshold:
                            # print(f"DEBUG: Early exit found at layer {layer_idx}, confidence={confidence:.4f}")
                            # 在上一探测层检测到高置信度，触发并行草稿流 B
                            draft_token = prev_draft_token_tensor.item()

                            stream_b_input = torch.tensor([[draft_token]], device=self.device)
                            # 关键修改：Stream B 写入的是下一个位置 (current_pos + 1)
                            # 即使预测错误，这个位置的数据也是“未来”的，会被下次正确的计算覆盖
                            stream_b_pos = torch.tensor([[current_pos + 1]], device="cpu")

                            t_launch = time.perf_counter()
                            with torch.cuda.stream(self.stream_b), torch.inference_mode():
                                # 使用 CUDA Graph Replay
                                if self.use_cuda_graph:
                                    next_draft_hidden = self.graph_runner_b.replay(stream_b_input, stream_b_pos)
                                else:
                                    next_draft_hidden = self.model(
                                        input_ids=stream_b_input,
                                        position_ids=stream_b_pos.to(self.device, non_blocking=True),
                                        kv_cache=self.main_cache,
                                        start_layer=0,
                                        end_layer=self.stream_b_end_layer
                                    )
                                next_draft_token_tensor_b, next_prob_b = self._probe(next_draft_hidden)
                            self.timings["stream_b_launch"] += time.perf_counter() - t_launch

                            exit_found = True

                    # 更新上一探测点
                    prev_layer = layer_idx + 1
                    prev_draft_token_tensor = draft_token_tensor
                    prev_prob_tensor = prob_tensor

                # 循环结束后，如果还没有退出，hidden 已经在最后一个探测层；
                # 后续终结流程中会继续把它跑到最后一层。
                # 3. 终结流程
                t_fin = time.perf_counter()
                with torch.inference_mode():
                    hidden = self._finish_to_logits(hidden, pos_gpu, prev_layer)
                if exit_found:
                    if self.verbose:
                        print("DEBUG: Finalizing with exit found")
                    # 已经启动了 流 B
                    # 流 A（验证）已经在循环中完成了所有层的执行
                    # 流 A（验证）已经在循环中完成了所有层的执行
                    # 现在只需从 流 A 获取最终 token

                    # 对 流 A 的最终 hidden 状态应用规范化/LM Head
                    with torch.inference_mode():
                        # 确保 hidden 是形状 [batch, 1, hidden_size]
                        # 如果 hidden 是 logits（vocab_size），说明发生了异常
                        # 但在此处 hidden 来自循环。
                        
                        # 调试：检查形状
                        # 打印：print(f"Final hidden shape: {hidden.shape}")
                        
                        # CleanQwen3ForCausalLM.forward 只有在 end_layer 为 None 或最后一层时才应用 Norm
                        # 但在这里我们手动调用 model.model.norm
                        # 回想一下：如果循环执行到第 35 层，`hidden` 即为第 35 层的输出
                        # CleanQwen3Model.forward 仅在 end_layer == len(layers) 时应用 norm
                        # 在循环中，我们传入 end_layer=layer_idx+1
                        # 最后一次迭代：layer_idx=35，end_layer=36
                        # 所以 CleanQwen3Model.forward(..., end_layer=36) 会自动归一化！
                        # 因此，若循环完成，`hidden` 已经归一化。
                        
                        # 再次确认 CleanQwen3Model.forward 的逻辑
                        # 如果 end_layer == len(self.layers)：hidden_states = self.norm(hidden_states)
                        
                        # 循环中：
                        # 例如 for layer_idx in range(29, 36)：
                        #   next_hidden = model(..., end_layer=layer_idx+1)
                        # 最后一轮：layer_idx=35，end_layer=36
                        # 所以 next_hidden 确实被归一化了。
                        
                        # 而且 CleanQwen3ForCausalLM.forward 的行为是：
                        # 如果 end_layer == len(self.model.layers)：返回 logits
                        # 否则返回 hidden_states
                        
                        # 因此当调用 model(..., end_layer=36) 时，它返回的是 LOGITS！
                        # 这就是形状不匹配的原因
                        # 在循环最后一次迭代中，`hidden` 成为了 logits。
                        
                        pass

                    # 如果 hidden 已经是 logits（来自循环最后一次迭代）
                    if hidden.shape[-1] == self.model.model.config['vocab_size']:
                        logits = hidden
                    else:
                        # 如果循环完成，这种情况不应该出现
                        hidden = self.model.model.norm(hidden)
                        logits = self.model.lm_head(hidden)
                        
                    true_token = torch.argmax(logits[:, -1, :]).item()
                    
                    # 等待 流 B 完成
                    torch.cuda.synchronize()
                    
                    next_draft_token = next_draft_token_tensor_b.item()
                    next_confidence = next_prob_b.item()
                    
                    # 验证结果
                    if true_token == draft_token:
                        # 命中 (Hit)
                        hits += 1
                        generated_ids.append(true_token)
                        curr_token_id = true_token
                        
                        # 关键修改：如果命中，Stream B 计算的 KV (在 pos+1) 是有效的
                        # 我们直接接受它，并尝试继续并行
                        
                        if next_confidence > self.threshold:
                            draft_success = True
                            draft_hidden_states = next_draft_hidden
                            draft_token_id = next_draft_token
                            self.current_exit_layer = self.stream_b_end_layer
                        else:
                            draft_success = False
                    else:
                        # 未命中 (Miss)
                        misses += 1
                        generated_ids.append(true_token)
                        curr_token_id = true_token
                        
                        # 关键修改：如果未命中，Stream B 在 pos+1 写入的数据是脏的
                        # 但我们不需要显式清除它。
                        # 下一轮循环开始时，step 会增加 1，current_pos 也会增加 1 (变成刚才的 pos+1)
                        # 我们会用正确的 true_token 重新计算这一步 (串行模式)
                        # 这次计算会覆盖掉刚才 Stream B 写入的脏 KV。
                        
                        draft_success = False
                else:
                    if self.verbose:
                        print("DEBUG: No exit found, running to end")
                    # 未找到退出点
                    # 是否需要检查最后一层？
                    # 是否需要检查最后一层？
                    # 由于我们检查的是 `prev`，循环实际跑到 `num_layers - 2`
                    # 是否要再检验最后一层 (`num_layers - 1`)？
                    # 实际上，到了末尾就直接取最终输出。
                    
                    with torch.inference_mode():
                        # 逻辑同上：hidden 可能已经是 logits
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
        total_verified = hits + misses
        hit_rate = hits / total_verified if total_verified else 0.0
        print(f"\nStats: Hits={hits}, Misses={misses}, Serial={serial_steps}, HitRate={hit_rate:.2%}")
        print("Timings:")
        for k, v in self.timings.items():
            print(f"  {k}: {v:.4f}s")
        return self.tokenizer.decode(generated_ids)

if __name__ == "__main__":
    # 测试
    from clean_loader import load_hf_weights
    from transformers import AutoTokenizer
    
    MODEL_PATH = "/data1/workspace/jingzhe/models/Qwen3-8B"
    DEVICE = os.environ.get("DEVICE", "cuda:0")
    DTYPE = torch.bfloat16
    max_new_tokens = int(os.environ.get("MAX_NEW_TOKENS", "8"))
    threshold = float(os.environ.get("THRESHOLD", "0.8"))
    debug_serial = os.environ.get("DEBUG_SERIAL", "0") == "1"
    verbose = os.environ.get("VERBOSE", "0") == "1"
    start_check_layer = int(os.environ.get("START_CHECK_LAYER", "28"))
    stream_b_end_layer = int(os.environ.get("STREAM_B_END_LAYER", "10"))
    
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
    
    pi = ParallelInference(
        model, 
        tokenizer, 
        start_check_layer=start_check_layer, 
        stream_b_end_layer=stream_b_end_layer, # 恢复到 10 层以便观察并行效果
        threshold=threshold, 
        device=DEVICE,
        use_cuda_graph=False, # 启用 CUDA Graph
        debug_serial=debug_serial,    # 设置为 True 可强制串行，对比时间差异
        verbose=verbose
    )
    
    prompt = "请解释一下量子纠缠的基本原理，并给出一个通俗易懂的例子。"
    print(f"Prompt: {prompt}")
    print(f"Max New Tokens: {max_new_tokens}")
    
    t0 = time.time()
    output = pi.generate(prompt, max_new_tokens=max_new_tokens)
    t1 = time.time()
    
    print(f"\nOutput: {output}")
    print(f"Time: {t1-t0:.4f}s")
