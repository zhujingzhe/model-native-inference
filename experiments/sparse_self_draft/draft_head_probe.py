"""Measured W8 draft-only LM head. Target and multi-token verification stay BF16."""
import argparse
import json
from pathlib import Path
import types

from safetensors import safe_open
import torch
import triton
import triton.language as tl

from quant_draft import quantize


@triton.jit
def _linear_w8(X,W,S,Y,H:tl.constexpr,V:tl.constexpr,BO:tl.constexpr,BK:tl.constexpr):
    rows=tl.program_id(0)*BO+tl.arange(0,BO)
    groups=tl.arange(0,BK//128)
    within=tl.arange(0,128)
    acc=tl.zeros((BO,BK//128),tl.float32)
    for block in range(tl.cdiv(H,BK)):
        gi=block*(BK//128)+groups
        cols=gi[:,None]*128+within[None,:]
        x=tl.load(X+cols,cols<H,other=0).to(tl.float32)
        w=tl.load(W+rows[:,None,None]*H+cols[None,:,:],
                  (rows[:,None,None]<V)&(cols[None,:,:]<H),other=0).to(tl.float32)
        s=tl.load(S+rows[:,None]*(H//128)+gi[None,:],
                  (rows[:,None]<V)&(gi[None,:]<H//128),other=0).to(tl.float32)
        acc+=tl.sum(w*x[None,:,:],2)*s
    tl.store(Y+rows,tl.sum(acc,1),rows<V)


def linear_w8(x,w,scales,bo=4,bk=512):
    assert x.is_cuda and x.dtype==torch.bfloat16 and x.is_contiguous()
    assert x.numel()==x.shape[-1] and x.shape[-1]==w.shape[1]
    assert w.dtype==torch.int8 and w.is_contiguous() and scales.is_contiguous()
    v,h=w.shape
    assert h%128==0 and scales.shape==(v,h//128)
    out=torch.empty((*x.shape[:-1],v),device=x.device,dtype=torch.bfloat16)
    _linear_w8[(triton.cdiv(v,bo),)](x,w,scales,out,H=h,V=v,BO=bo,BK=bk,num_warps=4)
    return out


@torch.inference_mode()
def install_draft_head(h,actions=None):
    """Install BEFORE graph capture; selected actions are resolved at capture time.

    None enables every non-full one-token action. A set can restrict the change
    to newly declared candidates while an incumbent keeps its original BF16
    head. Mutating that set only affects subsequent captures, not saved graphs.
    The original target parameter is never modified.
    """
    head=h.model.lm_head
    assert not hasattr(head,'draft_head_quant'), 'already installed'
    assert head.bias is None
    packed=quantize(head.weight,8)
    original=head.forward
    h.draft_head_actions=None if actions is None else set(actions)
    def forward(module,x):
        selected=h.draft_head_actions
        if h.action=='full' or x.numel()!=x.shape[-1] or (selected is not None and h.action not in selected):
            return original(x)
        return linear_w8(x,*packed)
    head.forward=types.MethodType(forward,head)
    head.draft_head_quant=packed
    return sum(t.numel()*t.element_size() for t in packed)


def graph_time(fn,rounds=60):
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=fn()
    for _ in range(5):graph.replay()
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(rounds):graph.replay()
    b.record();b.synchronize()
    return a.elapsed_time(b)/rounds


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--native-hidden',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(4);torch.manual_seed(4829)
    model_path=Path('/data1/hf_models/Qwen3-8B')
    index=json.loads((model_path/'model.safetensors.index.json').read_text())['weight_map']
    with safe_open(model_path/index['lm_head.weight'],framework='pt',device='cuda') as reader:
        weight=reader.get_tensor('lm_head.weight')
    packed=quantize(weight,8)
    x=torch.randn((1,1,weight.shape[1]),device='cuda',dtype=torch.bfloat16)
    native=lambda:torch.nn.functional.linear(x,weight)
    ref=native()
    rows=[]
    for name,fn in [('bf16',native),('w8',lambda:linear_w8(x,*packed))]:
        y=fn()
        row={'name':name,'ms_trials':[graph_time(fn) for _ in range(3)],
             'random_hidden_relative_l2':float((y.float()-ref.float()).norm()/ref.float().norm()),
             'random_hidden_top1_equal':bool(y.argmax()==ref.argmax())}
        rows.append(row);print(json.dumps(row),flush=True)
    result={'weight_shape':list(weight.shape),'quant_bytes':sum(t.numel()*t.element_size() for t in packed),
            'micro_rows':rows,'scope':'single-token head only, graph warm, random hidden is not accuracy evidence'}
    if args.native_hidden:
        from transformers import AutoModelForCausalLM,AutoTokenizer
        model=AutoModelForCausalLM.from_pretrained(str(model_path),dtype=torch.bfloat16,
             device_map='cuda:0',attn_implementation='sdpa',local_files_only=True).eval().requires_grad_(False)
        tokenizer=AutoTokenizer.from_pretrained(str(model_path),local_files_only=True)
        dataset=json.loads(Path('results/engineering_holdout/dataset.json').read_text())
        print('dataset_keys',list(dataset),flush=True)
        prompts=dataset['validation'][:4]
        numerics=[]
        for row in prompts:
            text=tokenizer.apply_chat_template([{'role':'user','content':row['prompt']}],tokenize=False,
                                               add_generation_prompt=True,enable_thinking=False)
            ids=tokenizer(text,return_tensors='pt',add_special_tokens=False).input_ids.cuda()
            cache=None
            for step in range(8):
                body=model.model(input_ids=ids,past_key_values=cache,use_cache=True)
                cache=body.past_key_values
                hidden=body.last_hidden_state[:,-1:].contiguous()
                full=model.lm_head(hidden);q=linear_w8(hidden,*packed)
                numerics.append({'prompt_id':row['id'],'step':step,
                    'relative_l2':float((q.float()-full.float()).norm()/full.float().norm()),
                    'top1_equal':bool(q.argmax()==full.argmax()),
                    'bf16_margin':float(full.float().topk(2).values.diff().abs().item())})
                ids=full.argmax(-1)
        result['native_hidden_numerics']=numerics
        result['native_hidden_scope']='4 existing validation prompts, 8 native tokens each, no fresh test'
        print(json.dumps({'native_top1_equal':sum(r['top1_equal'] for r in numerics),'total':len(numerics)}),flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    main()
