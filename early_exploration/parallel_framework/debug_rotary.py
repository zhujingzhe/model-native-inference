import torch
from transformers import AutoModelForCausalLM

MODEL_PATH = "/data1/workspace/jingzhe/models/Qwen3-8B"

try:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        device_map="cuda", # Load on GPU
        trust_remote_code=True,
        torch_dtype=torch.bfloat16
    )
    
    attn = model.model.layers[0].self_attn
    import inspect
    print(inspect.getsource(attn.forward))
    
    rotary_emb = model.model.rotary_emb
    print(f"Rotary Embedding Type: {type(rotary_emb)}")
    
    # Hook to check q shape
    def print_q_shape(module, input, output):
        # output is (batch, seq, hidden)
        # We want to check q inside forward, but we can't easily.
        # We can check q_proj output
        print(f"Debug Q_proj out: {output.shape}")
        
    model.model.layers[0].self_attn.q_proj.register_forward_hook(print_q_shape)
    
    # Run forward
    input_ids = torch.tensor([[1, 2, 3]]).cuda()
    model(input_ids)


    
except Exception as e:
    print(f"Error: {e}")
