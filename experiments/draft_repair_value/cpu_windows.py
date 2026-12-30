"""Auxiliary CPU ablation. W8 is dequantized before BF16 matmul, not CUDA arithmetic."""
import argparse
import json
import os
import resource
import sys
import time
import traceback

from paths import C04, MODEL, ROOT, RESULTS, SEED, fingerprint, selected, write

START = time.monotonic()
WAIT = 0.
assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, DynamicCache
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

sys.path.insert(0, str(ROOT.parent / '稀疏自推测'))
from quant_draft import quantize, dequantize


def checkpoint():
    global WAIT
    started = time.monotonic()
    while any(not f.with_name('end.json').exists() for f in RESULTS.glob('run_*/start.json')):
        time.sleep(3)
    WAIT += time.monotonic()-started


def load_pt(path):
    return torch.load(path, map_location='cpu', weights_only=True, mmap=True)


def weight(w):
    assert w.dtype == torch.bfloat16
    q, s = quantize(w, 8)
    return dequantize(q, s, 8)


def archived(model, rows, old):
    examples, details = [], []
    for row in rows:
        checkpoint()
        key = row['id']
        saved = load_pt(C04 / 'teacher' / (key.replace(':','_') + '.pt'))
        tokens = old[key]
        n = len(tokens)-1
        start = len(saved['tokens'])-1
        p = saved['prefix_base']
        assert saved['tokens'] == tokens[:start+1] and row['input_ids'] == saved['input_ids']
        kv = saved['kv']
        errors = []
        if start < n:
            cache = DynamicCache(config=model.config)
            for li, (k,v) in enumerate(kv):
                cache.update(k, v, li)
            x = torch.tensor([tokens[start:n]])
            assert cache.get_seq_length() == p+start
            output = model(input_ids=x, past_key_values=cache, use_cache=True)
            prediction = output.logits[0].argmax(dim=-1).tolist()
            errors = [j+start+1 for j, t in enumerate(prediction) if t != tokens[j+start+1]]
            kv = [(layer.keys, layer.values) for layer in cache.layers]
            assert len(prediction) == n-start and len(kv) == 36
        assert all(k.shape == v.shape == (1, 8, p+n, 128) for k, v in kv)
        examples.append(dict(id=key, category=row['category'], p=p, n=n, kv=kv, tokens=tokens))
        details.append(dict(id=key, n=n, saved=start, estimated=n-start, teacher_mismatch_positions=errors))
    return examples, details


def attend(q,k,v,cached,initial):
    """Group four query heads per KV head. Each window sees its own causal draft KV."""
    b = q.shape[0]
    hist_k, hist_v = cached
    hist = hist_k.shape[-2]
    past = torch.arange(hist)[None, :] < initial[:, None]
    causal = torch.arange(8)[None,:] <= torch.arange(8).repeat_interleave(4)[:, None]
    mask = torch.cat([past[:,None,:].expand(-1,32,-1), causal[None].expand(b,-1,-1)], dim=2)[:,None]
    all_k = torch.cat([hist_k.expand(b,-1,-1,-1), k.transpose(1,2)], dim=2)
    all_v = torch.cat([hist_v.expand(b,-1,-1,-1), v.transpose(1,2)], dim=2)
    grouped = q.reshape(b,8,8,4,128).permute(0,2,1,3,4).reshape(b,8,32,128)
    result = F.scaled_dot_product_attention(grouped, all_k, all_v, attn_mask=mask)
    return result.reshape(b,8,8,4,128).permute(0,2,1,3,4).reshape(b,8,4096)


def check_attention():
    b=3
    q,k,v,hk,hv = [torch.randn(shape, dtype=torch.bfloat16) for shape in
                   [(b,8,32,128),(b,8,8,128),(b,8,8,128),(1,8,32,128),(1,8,32,128)]]
    starts = torch.tensor([7, 19, 32])
    batched = attend(q,k,v,(hk,hv),starts)
    max_err = 0.
    for i, start in enumerate(starts.tolist()):
        for j in range(8):
            keys, values = [torch.cat([old[0,:,:start], fresh[i,:j+1].transpose(0,1)],
                            dim=1).repeat_interleave(4,0).float() for old,fresh in [(hk,k),(hv,v)]]
            single = F.scaled_dot_product_attention(q[i,j,:,None,:].float(), keys, values).reshape(4096)
            max_err = max(max_err, float((batched[i,j].float()-single).abs().max()))
    assert max_err < .02
    return max_err


def attention_phase(block, hid, li, examples, positions, rope):
    m = block.self_attn
    qw,kw,vw,ow = [weight(mod.weight) for mod in [m.q_proj, m.k_proj, m.v_proj, m.o_proj]]
    off = 0
    for ex in examples:
        for j in range(0, ex['n'], 64):
            subset = slice(off+j, off+min(j+64,ex['n']))
            base = hid[subset]
            x = block.input_layernorm(base)
            q = m.q_norm(F.linear(x,qw).view(-1,8,32,128))
            k = m.k_norm(F.linear(x,kw).view(-1,8,8,128))
            v = F.linear(x,vw).view(-1,8,8,128)
            q,k = apply_rotary_pos_emb(q,k,rope[0][subset],rope[1][subset],unsqueeze_dim=2)
            z = attend(q,k,v,ex['kv'][li],positions[subset,0])
            base.add_(F.linear(z,ow))
        off += ex['n']
    assert off == len(hid)


def mlp_phase(block, x, pack, order):
    if pack is None:
        a = weight(block.mlp.gate_proj.weight[order])
        b = weight(block.mlp.up_proj.weight[order])
        g = torch.cat([a,b])
        d = weight(block.mlp.down_proj.weight[:,order].contiguous())
    else:
        assert pack['bits'] == 8
        g = dequantize(pack['wg'][0], pack['sg'][0], 8)
        d = dequantize(pack['wd'][0], pack['sd'][0], 8)
    for base in x.split(256):
        gate, up = F.linear(block.post_attention_layernorm(base),g).chunk(2,dim=-1)
        base.add_(F.linear(F.silu(gate)*up, d))


@torch.inference_mode()
def run(out):
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    print('attention control', check_attention(), 's', round(time.monotonic()-START, 2))
    checkpoint()
    old = {r['id']:r['outputs']['ar']['tokens'] for r in
           map(json.loads,(C04 / 'results/natural/records.jsonl').read_text().splitlines())}
    model = AutoModelForCausalLM.from_pretrained(str(MODEL), local_files_only=True, device_map='cpu',
            dtype=torch.bfloat16, attn_implementation='sdpa').eval().requires_grad_(False)
    assert all(x.device.type == 'cpu' for x in model.parameters())
    rows = sorted(selected(),key=lambda x: x['category']!='math')
    print('loaded', time.monotonic()-START)
    examples, details = archived(model, rows, old)
    write(out / 'teacher.json', details)
    print('teacher suffix', sum(len(t['teacher_mismatch_positions']) for t in details),
          '/',sum(t['estimated'] for t in details), 's', round(time.monotonic()-START,2))
    banks = {domain:load_pt(C04 / 'training' / (domain+'_category') / 'packed_w8.pt')
             for domain in ['math', 'code']}
    plans = load_pt(ROOT.parent / 'category_neuron_selection/masks/plans.pt')
    channels = plans['100:fullw8']['channels']
    assert all(p.numel() == 12288 for p in channels)
    idx = torch.cat([torch.tensor(ex['tokens'][:-1]+[0]*7).unfold(0,8,1) for ex in examples])
    positions = torch.cat([ex['p']+torch.arange(ex['n'])[:,None]+torch.arange(8) for ex in examples])
    split = sum(ex['n'] for ex in examples if ex['category']=='math')
    h = model.model
    full = h.embed_tokens(idx)
    cat = full.clone()
    rope = h.rotary_emb(full, positions)
    assert full.shape == (2509,8,4096) and split == 2146
    for li, block in enumerate(h.layers):
        checkpoint()
        attention_phase(block, full, li, examples, positions, rope)
        attention_phase(block, cat, li, examples, positions, rope)
        checkpoint()
        mlp_phase(block, full, None, channels[li])
        mlp_phase(block, cat[:split], banks['math']['layers'][li], None)
        mlp_phase(block, cat[split:], banks['code']['layers'][li], None)
        print('LAYER', li+1, 's', round(time.monotonic()-START-WAIT,2), 'paused_s', round(WAIT,1))
    checkpoint()
    head = weight(model.lm_head.weight)
    records = [dict(id=e['id'], category=e['category'], tokens=e['tokens']) for e in examples]
    for key, hid in [('full',full),('cat',cat)]:
        guesses, margins = [], []
        for x in hid.split(32):
            checkpoint()
            logits = F.linear(h.norm(x), head)
            best = logits.topk(2,dim=-1).values.float()
            guesses.extend(logits.argmax(-1).tolist())
            margins.extend((best[:,:,0]-best[:,:,1]).tolist())
        off = 0
        for r,ex in zip(records,examples):
            n = ex['n']
            r[key] = dict(predictions=guesses[off:off+n], margins=margins[off:off+n])
            off += n
    write(out / 'windows.json', records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    dest = RESULTS / parser.parse_args().run
    dest.mkdir(exist_ok=False)
    write(dest / 'cpu_start.json', dict(time=time.time(), threads=6, cuda_visible=os.environ['CUDA_VISIBLE_DEVICES'],
          torch=str(torch.__version__), argv=sys.argv, script=fingerprint(ROOT/'cpu_windows.py'),
          protocol=fingerprint(ROOT/'CPU_PROTOCOL.md')))
    try:
        run(dest)
    except Exception:
        write(dest / 'failure.json', dict(error=traceback.format_exc()))
        raise
    finally:
        write(dest / 'cpu_end.json', dict(time=time.time(), elapsed_s=time.monotonic()-START, paused_s=WAIT,
              cpu_s=time.process_time(), maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
