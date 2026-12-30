"""Targeted cache and attention checks when extending the frozen draft toK8."""
import torch
import torch.nn.functional as F
from decode_attention import attention


@torch.inference_mode()
def check_long_block(h,runner,ids,k,action='w100'):
    rows=[]
    for anchor in (0,16):
        runner.prefill(ids)
        for _ in range(anchor):runner.replay('full',1)
        prefix=int(runner.start.item());original=[(l.keys[:,:,:prefix].clone(),l.values[:,:,:prefix].clone()) for l in runner.cache.layers]
        inputs=[runner.token.clone()]
        for _ in range(k):inputs.append(runner.replay(action,1).clone())
        assert all(torch.equal(key,l.keys[:,:,:prefix]) and torch.equal(value,l.values[:,:,:prefix]) for (key,value),l in zip(original,runner.cache.layers))
        runner.inputs[k+1].copy_(torch.cat(inputs,1));runner.start.fill_(prefix);logits=[]
        handle=h.model.lm_head.register_forward_hook(lambda m,a,y:logits.append(y.clone()))
        runner.forward('full',k+1)
        for l in runner.cache.layers:l.keys[:,:,prefix:].zero_();l.values[:,:,prefix:].zero_()
        runner.start.fill_(prefix);runner.forward('full',k+1);handle.remove()
        assert torch.equal(logits[0],logits[1])
        assert all(torch.equal(key,l.keys[:,:,:prefix]) and torch.equal(value,l.values[:,:,:prefix]) for (key,value),l in zip(original,runner.cache.layers))
        rows.append(dict(anchor=anchor,k=k,draft_prefix_immutable=True,target_prefix_immutable=True,cleared_future_logits_exact=True))
    q=k+1;cap=runner.max_cache;query=torch.randn(1,q,32,128,device='cuda',dtype=torch.bfloat16)
    keys=torch.randn(1,8,cap,128,device='cuda',dtype=torch.bfloat16);values=torch.randn_like(keys);start=torch.tensor(prefix,device='cuda')
    got=attention(query,keys,values,start,128**-.5)
    mask=torch.arange(cap,device='cuda')[None,:]<=(start+torch.arange(q,device='cuda'))[:,None]
    ref=F.scaled_dot_product_attention(query.transpose(1,2),keys,values,attn_mask=mask[None,None],enable_gqa=True).transpose(1,2)
    error=float((got.float()-ref.float()).abs().max());relative=float((got.float()-ref.float()).norm()/ref.float().norm())
    assert error<.02 and relative<.03,(error,relative)
    return dict(state_checks=rows,attention_sdpa=dict(q=q,capacity=cap,max_abs=error,relative_l2=relative),
        limit='Bounded state/numerical tests. Not proof of q1/qN bitwise agreement or global mathematical exactness.')
