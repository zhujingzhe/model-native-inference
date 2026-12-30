"""R04 held mixed-input reconstruction and R05 bounded equal-parameter fits."""
import json
from pathlib import Path
import time

from safetensors import safe_open
import torch
import torch.nn.functional as F

from probe import dump
from roadmap_long_common import CAMPAIGN
from roadmap_long_mixed_analysis import reduced_ridge,predict
from roadmap_r02 import plan


def main():
    torch.set_num_threads(2);began=time.monotonic();out=CAMPAIGN/'adapter_fit';out.mkdir(exist_ok=False)
    (out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    dump(out/'design.json',dict(layers=[6,18,29],training='24 actual mixed-state draft trajectories, fixed64 window; dev32 held prompts',
        objective='FFN verifier-output minus draft-output local hidden MSE only; all targets frozen',
        candidates='bias; rank6 normalized-input residual adapter with bias; ordinary down-projection LoRA rank4 without bias',
        equal_parameter_count_per_layer=53248,
        fitting='closed-form reduced-rank ridge, regularization .01 mean feature Gram diagonal; one fixed configuration, no development tuning',
        limitations='Local representability/fit diagnostic, not KL or top1 objective comparison. LoRA input uses native gate/up reconstruction at actual draft input; folded-and-requantized deployment must be evaluated separately.',
        stopping='Do not expand training objectives or rank sweep absent a folded candidate beating same-cost widening in closed loop.'))
    manifest=json.loads((CAMPAIGN/'mixed_trace/manifest.json').read_text());inputs={s:{k:[] for k in ('x','residual','target','activation','ids')} for s in ('train','validation')}
    for row in manifest:
        r=torch.load(CAMPAIGN/'mixed_trace'/row['path'],map_location='cpu',weights_only=True);s=row['split']
        for step in r['rounds']:
            if not step['valid_pre_eos']:continue
            inputs[s]['x'].append(step['draft_x']);inputs[s]['residual'].append(step['target_y'].float()-step['draft_y'].float())
            inputs[s]['target'].append(step['target_y']);inputs[s]['ids'].extend([row['id']]*2)
            if s=='train':inputs[s]['activation'].append(step['activation'][:,[6,18,29]])
    for s in inputs:
        for k in ('x','residual','target'):inputs[s][k]=torch.cat(inputs[s][k]).float()
    inputs['train']['activation']=torch.cat(inputs['train']['activation']).float()
    old=torch.load('results/neuron_calibration/scores.pt',map_location='cpu',weights_only=True)['global_scores']['activation']
    base=plan('base',[9216]*5,old);plans=torch.load(CAMPAIGN/'groups/plans.pt',map_location='cpu',weights_only=True)
    model=Path('/data1/hf_models/Qwen3-8B');index=json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
    fitted={};group_rows=[];adapter_rows=[]
    for local,li in enumerate((6,18,29)):
        weights={}
        for part in ('gate_proj','up_proj','down_proj'):
            key=f'model.layers.{li}.mlp.{part}.weight'
            with safe_open(model/index[key],framework='pt',device='cpu') as reader:weights[part]=reader.get_tensor(key).float()
        xdev=inputs['validation']['x'][:,local]
        # Preserve BF16 gate/up output and activation rounding used by the trace.
        gate=F.linear(xdev,weights['gate_proj']).bfloat16();up=F.linear(xdev,weights['up_proj']).bfloat16()
        adev=(F.silu(gate)*up).float();atrain=inputs['train']['activation'][:,local]
        full=adev@weights['down_proj'].T
        for cfg in plans:
            mask=torch.zeros(12288,dtype=torch.bool);mask[cfg['channels'][li]]=True
            error=(adev*(~mask))@weights['down_proj'].T
            group_rows.append(dict(layer=li,method=cfg['name'],relative_reconstruction_mse=float(error.square().sum()/full.square().sum()),
                scope='actual draft inputs, native gate/up/down reconstruction; excludes packed W8 arithmetic'))
        xt=inputs['train']['x'][:,local];yt=inputs['train']['residual'][:,local];yv=inputs['validation']['residual'][:,local]
        mean=yt.mean(0);adapter=reduced_ridge(xt,yt,rank=6,bias=True)
        channels=base['channels'][li];lora=reduced_ridge(atrain[:,channels],yt,rank=4,bias=False)
        assert adapter['u'].numel()+adapter['v'].numel()+adapter['ymean'].numel()==53248
        assert lora['u'].numel()+lora['v'].numel()==53248
        fitted[li]=dict(adapter=adapter,lora=lora,bias=mean,channels=channels)
        preds=dict(zero=torch.zeros_like(yv),bias=mean.expand_as(yv),adapter6=predict(xdev,adapter),lora4=predict(adev[:,channels],lora))
        mse={name:float((pred-yv).square().sum()/yv.square().sum()) for name,pred in preds.items()}
        per_prompt=[]
        for key in sorted(set(inputs['validation']['ids'])):
            idx=torch.tensor([i for i,v in enumerate(inputs['validation']['ids']) if v==key])
            per_prompt.append(dict(id=key,target_energy=float(yv[idx].square().sum()),
                errors={name:float((pred[idx]-yv[idx]).square().sum()) for name,pred in preds.items()}))
        adapter_rows.append(dict(layer=li,relative_mse=mse,per_prompt=per_prompt));print('ADAPTER',li,mse,flush=True)
        torch.save(fitted,out/'fits.pt');dump(out/'group_mixed_errors.json',group_rows);dump(out/'heldout_errors.json',adapter_rows)
    dump(out/'completion.json',dict(status='complete',seconds=time.monotonic()-began,
        train_positions=len(inputs['train']['x']),development_positions=len(inputs['validation']['x']),
        train_prompts=len(set(inputs['train']['ids'])),development_prompts=len(set(inputs['validation']['ids']))))


if __name__=='__main__':main()
