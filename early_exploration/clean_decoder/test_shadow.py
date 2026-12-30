import torch
from clean_cache import StaticKVCache, ShadowKVCache

def test_shadow_cache():
    print("Testing ShadowKVCache...")
    
    # Setup
    n_layers = 2
    max_seq_len = 10
    head_dim = 4
    n_kv_heads = 1
    device = "cpu" # Use CPU for simple logic test
    dtype = torch.float32
    
    main_cache = StaticKVCache(1, max_seq_len, n_layers, n_kv_heads, head_dim, dtype, device)
    shadow_cache = ShadowKVCache(main_cache)
    
    # 1. Fill Main Cache with some history (pos 0, 1)
    # Layer 0
    k0 = torch.ones((1, 1, 2, 4)) * 0.1
    v0 = torch.ones((1, 1, 2, 4)) * 0.2
    main_cache.k_cache[0, :, :, :2, :] = k0
    main_cache.v_cache[0, :, :, :2, :] = v0
    
    print("Main Cache Initialized (Pos 0-1).")
    
    # 2. Update Shadow Cache (Pos 2)
    # New token
    k_new = torch.ones((1, 1, 1, 4)) * 0.9
    v_new = torch.ones((1, 1, 1, 4)) * 0.8
    pos_ids = torch.tensor([[2]], dtype=torch.long)
    
    print("Updating Shadow Cache at Pos 2...")
    k_out, v_out = shadow_cache.update(k_new, v_new, layer_idx=0, position_ids=pos_ids)
    
    # Check Output (Should be History + New)
    # History: 2 tokens. New: 1 token. Total: 3.
    assert k_out.shape == (1, 1, 3, 4)
    assert torch.allclose(k_out[:, :, :2, :], k0)
    assert torch.allclose(k_out[:, :, 2, :], k_new)
    print("Shadow Update Output Correct.")
    
    # Check Main Cache Isolation (Should NOT have changed at pos 2)
    main_val_at_2 = main_cache.k_cache[0, :, :, 2, :]
    assert torch.all(main_val_at_2 == 0)
    print("Main Cache Isolation Verified (Pos 2 is empty).")
    
    # 3. Merge
    print("Merging Shadow to Main...")
    shadow_cache.merge_to_main(pos_ids)
    
    # Check Main Cache Update
    main_val_at_2 = main_cache.k_cache[0, :, :, 2:3, :]
    assert torch.allclose(main_val_at_2, k_new)
    print("Merge Verified.")
    
    # Check Local Clear
    assert len(shadow_cache.local_k) == 0
    print("Shadow Cache Cleared.")
    
    print("SUCCESS: ShadowKVCache works as expected.")

if __name__ == "__main__":
    test_shadow_cache()
