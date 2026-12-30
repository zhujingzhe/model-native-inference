"""Optional diagnostic extension; no changes to vLLM or target mathematics.

GPU event spans include stream-idle/launch time, NOT sum-of-kernel busy time.
CPU spans can overlap GPU spans and must not be added to them. Profiling runs
are diagnostic only, never evidence of end-to-end speedup.
"""
import os
import time
from functools import partial

import torch
import triton

from roadmap_long_vllm_proposer import SparseProposer as OriginalProposer, _gather


class SparseProposer(OriginalProposer):
    @torch.inference_mode()
    def bind(self,worker,mode,width=100,k=8):
        self.profile=os.getenv('FOLLOWUP_PROFILE','0')=='1'
        self.events=[];self.round_records=[];self.last_draft={}
        tile=os.getenv('FOLLOWUP_W8_BO')
        if tile:
            import neuron_mask_explore
            from framework_followup_kernels import execute_dense
            assert int(tile) in (1,2,4,8,16)
            neuron_mask_explore.execute_experts=partial(execute_dense,bo=int(tile))
        attention_w8=os.getenv('FOLLOWUP_ATTENTION_W8','0')=='1'
        import roadmap_long_common
        original_setup=roadmap_long_common.setup_dense
        if attention_w8:
            from framework_followup_attention import install_attention_w8
            def setup(*args,**kwargs):
                h,sizes=original_setup(*args,**kwargs)
                sizes['attention_w8_bytes']=install_attention_w8(h)
                return h,sizes
            roadmap_long_common.setup_dense=setup
        try:description=super().bind(worker,mode,width,k)
        finally:roadmap_long_common.setup_dense=original_setup
        description.update(followup_profile=self.profile,
            dense_w8_row_tile=int(tile) if tile else None,
            draft_attention_w8=attention_w8,
            diagnostic_timing_only=self.profile,
            event_semantics='CUDA stream elapsed spans; includes launch gaps; CPU spans overlap GPU')
        if self.profile:
            self._instrument_native()
        return description

    def _event(self):
        event=torch.cuda.Event(enable_timing=True);event.record();return event

    def _instrument_native(self):
        for name in ('execute_model','sample_tokens'):
            original=getattr(self.native,name)
            def wrapped(*args,_name=name,_original=original,**kwargs):
                if _name=='execute_model':
                    sched=args[0] if args else kwargs['scheduler_output']
                    self.current_schedule=dict(req_ids=list(sched.num_scheduled_tokens),
                        scheduled_tokens=dict(sched.num_scheduled_tokens),
                        speculative_lengths={k:len(v) for k,v in sched.scheduled_spec_decode_tokens.items()})
                record=dict(stage=_name,**self.current_schedule)
                began=time.perf_counter();a=self._event()
                result=_original(*args,**kwargs)
                b=self._event();record['host_wall_ms']=(time.perf_counter()-began)*1000
                self.events.append((record,a,b))
                return result
            setattr(self.native,name,wrapped)

    @torch.inference_mode()
    def propose(self,sampled_token_ids,num_tokens_no_spec,token_ids_cpu,slot_mappings=None):
        # Uninstrumented extension is exactly the original path.
        if not self.profile:
            return super().propose(sampled_token_ids,num_tokens_no_spec,token_ids_cpu,slot_mappings)
        assert self.ready
        self.calls+=1;result=[];cap=self.runner.max_cache
        for row,sampled in enumerate(sampled_token_ids):
            rid=self.native.input_batch.req_ids[row]
            prior=self.last_draft.pop(rid,None)
            if prior is not None:
                prior['committed_after_verification']=len(sampled)
                prior['accepted_draft_tokens']=max(0,len(sampled)-1)
            prefix=int(num_tokens_no_spec[row])-1
            request=self.native.requests[rid]
            remaining=request.sampling_params.max_tokens-len(request.output_token_ids)
            if (self.mode=='custom_off' or (self.mode=='custom_load' and len(sampled_token_ids)>1)
                or not sampled or prefix+self.k+1>=cap or remaining<self.k+1):
                result.append([]);self.fallback+=1;continue
            assert int(token_ids_cpu[row,prefix])==sampled[-1]
            record=dict(stage='proposal',req_id=rid,prefix=prefix,k=self.k)
            began=time.perf_counter();events=[self._event()]
            blocks=self.block_table[row]
            for source,dest in zip(self.sources,self.runner.cache.layers):
                _gather[(triton.cdiv(cap*8*128,1024),)](source,blocks,dest.keys,dest.values,prefix,cap,8,128,source.shape[2],*source.stride(),1024,num_warps=4)
            events.append(self._event());record['gather_host_enqueue_ms']=(time.perf_counter()-began)*1000
            t=time.perf_counter();self.runner.start.fill_(prefix);self.runner.token.fill_(sampled[-1]);tokens=[]
            for _ in range(self.k):tokens.append(self.runner.replay(self.action,1).clone())
            events.append(self._event());record['draft_host_enqueue_ms']=(time.perf_counter()-t)*1000
            t=time.perf_counter();proposed=torch.cat(tokens,1)[0].tolist()
            events.append(self._event());record['tolist_host_wait_ms']=(time.perf_counter()-t)*1000
            record['host_wall_ms']=(time.perf_counter()-began)*1000
            for label,a,b in zip(('gather','draft','return_to_host'),events,events[1:]):
                self.events.append((dict(stage=label,req_id=rid,prefix=prefix),a,b))
            self.round_records.append(record);self.last_draft[rid]=record
            result.append(proposed);self.proposed+=self.k
        return result


class SparseWorkerExtension:
    def roadmap_bind(self,mode,width=100,k=8):return self.model_runner.drafter.bind(self,mode,width,k)

    def roadmap_status(self):
        d=self.model_runner.drafter;torch.cuda.synchronize()
        records=[dict(r,gpu_stream_ms=a.elapsed_time(b)) for r,a,b in d.events]
        return dict(calls=d.calls,proposed_tokens=d.proposed,fallback_requests=d.fallback,
            first_prefix_gather_and_immutability_checked=d.checked,
            stages=records,rounds=d.round_records,**d.description)
