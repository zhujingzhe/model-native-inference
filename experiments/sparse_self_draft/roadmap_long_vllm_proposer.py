"""Fixed-version R21 custom proposer; native vLLM target, sampler and paged KV.

Single GPU. Read committed native KV into a separate draft scratch, then use
a frozen W8 draft. Extra weights/cache and copies are deliberately counted.
No upstream monkey patch; worker extension binds the read-only cache handles.
"""
import torch
import triton
import triton.language as tl


def dense_probe_without_accelerate(path):
    from probe import Probe
    from transformers import AutoModelForCausalLM,AutoTokenizer
    h=Probe.__new__(Probe)
    h.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
    h.model=AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).to('cuda').eval().requires_grad_(False)
    h.body=h.model.model;h.config=h.model.config;h.n=len(h.body.layers);h.moe=False
    h.action='full';h.rate=.5;h.capture=False;h.handles=[];h.packed={};h.keep={};h.live={}
    return h


@triton.jit
def _gather(Source,Blocks,DestK,DestV,Prefix,CAP:tl.constexpr,HK:tl.constexpr,D:tl.constexpr,
            PAGE:tl.constexpr,S0:tl.constexpr,S1:tl.constexpr,S2:tl.constexpr,S3:tl.constexpr,S4:tl.constexpr,B:tl.constexpr):
    idx=tl.program_id(0)*B+tl.arange(0,B);d=idx%D;pos=(idx//D)%CAP;head=idx//(D*CAP)
    valid=(head<HK)&(pos<Prefix)
    block=tl.load(Blocks+pos//PAGE,valid,other=0)
    address=block*S1+(pos%PAGE)*S2+head*S3+d*S4
    key=tl.load(Source+address,valid,other=0);value=tl.load(Source+S0+address,valid,other=0)
    tl.store(DestK+idx,key,valid);tl.store(DestV+idx,value,valid)


class SparseProposer:
    def __init__(self,vllm_config):
        assert vllm_config.parallel_config.tensor_parallel_size==1
        self.config=vllm_config;self.ready=False;self.calls=0;self.proposed=0;self.fallback=0;self.checked=False

    def load_model(self,*args,**kwargs):pass

    @torch.inference_mode()
    def bind(self,worker,mode,width=75,k=2):
        from roadmap_long_common import setup_dense,CampaignRunner
        previous_threads=torch.get_num_threads();before=torch.cuda.memory_allocated();reserved_before=torch.cuda.memory_reserved()
        self.native=worker.model_runner;self.mode=mode
        assert width in (75,100) and k in (1,2,3,4,8)
        self.k=k;self.action='w75' if width==75 else 'w100'
        assert type(self.native).__name__=='GPUModelRunner','Requires installed legacy runner custom_class API'
        self.h,sizes=setup_dense(probe_cls=dense_probe_without_accelerate);self.h.neuron_bank.pop('r02')
        if width==100:
            from neuron_mask_explore import install_channels
            from roadmap_r02 import plan
            size=install_channels(self.h,plan('w100',[12288]*5,torch.ones(36,12288)))
            bank=self.h.neuron_bank['w100'];self.h.neuron_bank={'w100':bank,'base':bank,5:bank}
            sizes['retained_packed_ffn_bytes']=size
        else:sizes['retained_packed_ffn_bytes']=sizes['packed_ffn_bytes']['w75']
        self.runner=CampaignRunner(self.h,.75,5,[k],max_cache=self.config.model_config.max_model_len)
        self.runner.capture(self.action,1);self.sources=[]
        for layer in worker.get_model().model.layers:
            cache=layer.self_attn.attn.kv_cache
            # Installed0.30 unified cache: [blocks, KVheads, page, K||V].
            # Backend code uses transpose(1,2).split(head_dim,-1); this is the
            # equivalent zero-copy [2,blocks,page,KVheads,head_dim] view.
            if cache.ndim==4:
                assert cache.shape[1]==8 and cache.shape[-1]==256,cache.shape
                cache=cache.unflatten(-1,(2,128)).permute(3,0,2,1,4)
            assert cache.ndim==5 and cache.dtype==torch.bfloat16,(cache.shape,cache.dtype)
            if cache.shape[0]!=2:
                assert cache.shape[1]==2,cache.shape;cache=cache.permute(1,0,2,3,4)
            assert cache.shape[-2:]==(8,128),cache.shape
            self.sources.append(cache)
        assert len(self.sources)==36 and len(self.native.input_batch.block_table.block_tables)==1
        self.block_table=self.native.input_batch.block_table.block_tables[0].block_table.gpu
        for source,dest in zip(self.sources,self.runner.cache.layers):assert source.data_ptr()!=dest.keys.data_ptr() and source.data_ptr()!=dest.values.data_ptr()
        self.ready=True;torch.set_num_threads(previous_threads)
        self.description=dict(mode=mode,draft_width_percent=width,draft_k=k,interface='vLLM0.30 custom_class + worker extension read-only KV binding; upstream unchanged',
            native_runner=type(self.native).__module__+'.'+type(self.native).__name__,
            source_cache_shapes=[list(s.shape) for s in self.sources],source_cache_strides=[list(s.stride()) for s in self.sources],
            added_allocated_bytes=torch.cuda.memory_allocated()-before,added_reserved_bytes=torch.cuda.memory_reserved()-reserved_before,
            prototype_sizes=sizes,r02_bank_removed_before_capture=True,loader='CPU then CUDA; no accelerate/device_map dependency',
            cache_contract='copy only committed native prefix into isolated draft cache; source paged KV read only; full native target verifies proposals',
            limitation='separate prototype attention/weights, including duplicate original BF16 tensors; not a weight-sharing implementation',
            torch_version=str(torch.__version__),cpu_threads=previous_threads)
        return self.description

    @torch.inference_mode()
    def propose(self,sampled_token_ids,num_tokens_no_spec,token_ids_cpu,slot_mappings=None):
        assert self.ready,'worker extension must bind proposer before requests'
        self.calls+=1
        if self.mode=='custom_off' or (self.mode=='custom_load' and len(sampled_token_ids)>1):
            self.fallback+=len(sampled_token_ids);return [[] for _ in sampled_token_ids]
        result=[];cap=self.runner.max_cache
        for row,sampled in enumerate(sampled_token_ids):
            prefix=int(num_tokens_no_spec[row])-1
            request=self.native.requests[self.native.input_batch.req_ids[row]]
            remaining=request.sampling_params.max_tokens-len(request.output_token_ids)
            if not sampled or prefix+self.k+1>=cap or remaining<self.k+1:
                result.append([]);self.fallback+=1;continue
            assert int(token_ids_cpu[row,prefix])==sampled[-1]
            blocks=self.block_table[row]
            for source,dest in zip(self.sources,self.runner.cache.layers):
                _gather[(triton.cdiv(cap*8*128,1024),)](source,blocks,dest.keys,dest.values,prefix,cap,8,128,source.shape[2],*source.stride(),1024,num_warps=4)
            before=None
            if not self.checked:
                pos=torch.arange(prefix,device='cuda');physical=blocks[pos//self.sources[0].shape[2]].long();offset=pos%self.sources[0].shape[2]
                before=[]
                for source,dest in zip(self.sources,self.runner.cache.layers):
                    key=source[0,physical,offset].permute(1,0,2).unsqueeze(0);value=source[1,physical,offset].permute(1,0,2).unsqueeze(0)
                    assert torch.equal(key,dest.keys[:,:,:prefix]) and torch.equal(value,dest.values[:,:,:prefix])
                    before.append((key.clone(),value.clone()))
            self.runner.start.fill_(prefix);self.runner.token.fill_(sampled[-1]);tokens=[]
            for _ in range(self.k):tokens.append(self.runner.replay(self.action,1).clone())
            proposed=torch.cat(tokens,1)[0].tolist();result.append(proposed);self.proposed+=self.k
            if before is not None:
                for (key,value),source,dest in zip(before,self.sources,self.runner.cache.layers):
                    assert torch.equal(key,dest.keys[:,:,:prefix]) and torch.equal(value,dest.values[:,:,:prefix])
                    assert torch.equal(key,source[0,physical,offset].permute(1,0,2).unsqueeze(0))
                    assert torch.equal(value,source[1,physical,offset].permute(1,0,2).unsqueeze(0))
                self.checked=True
        return result


class SparseWorkerExtension:
    def roadmap_bind(self,mode,width=75,k=2):return self.model_runner.drafter.bind(self,mode,width,k)

    def roadmap_status(self):
        d=self.model_runner.drafter
        return dict(calls=d.calls,proposed_tokens=d.proposed,fallback_requests=d.fallback,
                    first_prefix_gather_and_immutability_checked=d.checked,**d.description)
