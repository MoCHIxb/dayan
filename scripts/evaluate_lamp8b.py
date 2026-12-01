"""Native full1496 generation or full1500 selected-dev loss, explicit cloud opt-in."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import time
from personal_llm_data.personal_data import sha,read_rows
from personal_llm_data.personal_runtime import gpu_guard
from personal_llm_data.research_sft import encode_row
import research_lamp8b as design
from train_lamp8b import ROOT,validate_config,inputs_snapshot,verify_checkpoint

def render_row(row,profile):
    import copy
    if profile not in ('profile','no_profile'):raise ValueError('Explicit profile condition required')
    result=copy.deepcopy(row)
    if profile=='no_profile':result['messages']=design.without_profile(row['messages'][:-1])+[copy.deepcopy(row['messages'][-1])]
    return result

def evaluate(config_path,action,profile,output):
    cfg=design.load(config_path);rows=validate_config(cfg);snapshot=inputs_snapshot(cfg,config_path);run=ROOT/cfg['output_dir'];adapter_sha=None
    condition=('adapter_' if action=='adapter' else 'base_')+profile if action!='dev' else 'selected_dev'
    pred=output.with_suffix('.predictions.jsonl') if action!='dev' else output.with_suffix('.per_item.jsonl');partial=output.with_suffix('.partial.jsonl');receipt=output.with_suffix('.receipt.json')
    if any(p.exists() for p in (output,pred,partial,receipt)):raise FileExistsError('Previous generation/dev evidence retained; no automatic overwrite')
    if action in ('adapter','dev'):
        summary=design.load(run/'training_summary.json')
        if summary['status']!='completed_verified' or summary['inputs']!=snapshot:raise ValueError('Incomplete/changed training')
        verify_checkpoint(Path(summary['best_checkpoint']),snapshot);verify_checkpoint(run/'checkpoints/checkpoint-128',snapshot);adapter_sha=sha(run/'adapter/adapter_model.safetensors')
        if adapter_sha!=summary['adapter_sha256']:raise ValueError('Selected adapter identity differs')
    source=ROOT/cfg['data_dir']/('dev.jsonl' if action=='dev' else 'test.jsonl');source_sha=sha(source);records=read_rows(source);expected=1500 if action=='dev' else 1496
    if len(records)!=expected or len({str(r['id']) for r in records})!=expected:raise ValueError('Complete original source required')
    output.parent.mkdir(parents=True,exist_ok=True)
    import torch
    from transformers import AutoTokenizer
    from peft import PeftModel
    from personal_llm_data.model_loading import load_causal_model
    with gpu_guard(ROOT):
        if torch.cuda.device_count()!=1 or torch.cuda.get_device_name(0)!='NVIDIA GeForce RTX 4090':raise RuntimeError('Owner single4090 required')
        tok=AutoTokenizer.from_pretrained(str(ROOT/cfg['model_name_or_path']),local_files_only=True,trust_remote_code=False)
        if tok.pad_token_id is None:tok.pad_token=tok.eos_token
        encoded=[encode_row(tok,render_row(r,profile),cfg['model_key'],1536,128) for r in records];torch.cuda.reset_peak_memory_stats();start=time.monotonic();model=load_causal_model(str(ROOT/cfg['model_name_or_path']),cfg['quantization'])
        if cfg['quantization']=='none':model.to('cuda')
        if action in ('adapter','dev'):model=PeftModel.from_pretrained(model,str(run/'adapter'))
        model.eval();model.config.use_cache=action!='dev';torch.cuda.synchronize();load_seconds=time.monotonic()-start;start=time.monotonic();results=[];tokens=0
        with partial.open('x',encoding='utf-8') as f,torch.inference_mode():
            if action=='dev':
                from train_qwen_lora import SFTCollator
                collator=SFTCollator(tok.pad_token_id)
                for i,(r,(item,_)) in enumerate(zip(records,encoded),1):
                    batch={k:v.cuda() for k,v in collator([item]).items()};count=int((batch['labels'][:,1:]!=-100).sum().item())
                    if count<=0:raise ValueError('Missing supervised dev tokens')
                    with torch.autocast('cuda',dtype=torch.bfloat16):loss=float(model(**batch).loss.float().item())
                    if not math.isfinite(loss) or loss<0:raise ValueError('Nonfinite dev loss')
                    value=dict(id=r['id'],loss=loss,supervised_tokens=count);results.append(value);f.write(json.dumps(value)+'\n');f.flush()
                    if i%100==0:print(json.dumps(dict(condition=condition,completed=i,total=expected)),flush=True)
            else:
                eos=model.generation_config.eos_token_id;eos=[eos] if isinstance(eos,int) else list(eos or [])
                if tok.eos_token_id not in eos:eos.append(tok.eos_token_id)
                for i,(r,(_,prompt)) in enumerate(zip(records,encoded),1):
                    ids=torch.tensor([prompt],device='cuda');generated=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=128,do_sample=False,eos_token_id=eos,pad_token_id=tok.pad_token_id)[0,len(prompt):];tokens+=len(generated)
                    value=dict(id=r['id'],reference=r['messages'][-1]['content'],prediction=tok.decode(generated,skip_special_tokens=True).strip(),generated_tokens=len(generated),reached_max_new_tokens=len(generated)>=128);results.append(value);f.write(json.dumps(value,ensure_ascii=False)+'\n');f.flush()
                    if i%100==0 or i==expected:print(json.dumps(dict(condition=condition,completed=i,total=expected)),flush=True)
        torch.cuda.synchronize();elapsed=time.monotonic()-start;resources=dict(load_seconds=load_seconds,elapsed_seconds=elapsed,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
        if action=='dev':
            total=sum(r['supervised_tokens'] for r in results);nll=sum(r['loss']*r['supervised_tokens'] for r in results)/total
            try:ppl=math.exp(nll);ppl_status='finite'
            except OverflowError:ppl=None;ppl_status='overflow_nll_retained'
            value=dict(status='complete_full1500_native_dev',condition=condition,samples=1500,mean_record_loss=sum(r['loss'] for r in results)/1500,token_weighted_nll=nll,token_weighted_perplexity=ppl,perplexity_status=ppl_status,supervised_tokens=total,resources=resources)
        else:
            design.prediction_rows(records,results);resources.update(generated_tokens=tokens,tokens_per_second=tokens/elapsed,mean_seconds_per_record=elapsed/1496);value=dict(status='complete_full1496_native_generation',condition=condition,quality=design.quality(results),hit_generation_limit_count=sum(r['reached_max_new_tokens'] for r in results),resources=resources)
    if sha(source)!=source_sha or inputs_snapshot(cfg,config_path)!=snapshot:raise ValueError('Source/config/model/science changed during GPU work')
    partial.rename(pred);design.fresh(output,value);design.fresh(receipt,dict(config=str(config_path),condition=condition,inputs=snapshot,source_sha256=source_sha,adapter_sha256=adapter_sha,rows_sha256=sha(pred),metrics_sha256=sha(output),evaluator_sha256=sha(Path(__file__)),command=[__import__('sys').executable,*__import__('sys').argv]))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True,type=Path);p.add_argument('--action',choices=['base','adapter','dev'],required=True);p.add_argument('--profile',choices=['profile','no_profile'],default='profile');p.add_argument('--output',required=True,type=Path);p.add_argument('--execute',action='store_true');a=p.parse_args();os.chdir(ROOT)
    if not a.execute:print(json.dumps(dict(executable=False,action=a.action,profile=a.profile,records=1500 if a.action=='dev' else 1496)));return
    if platform.system()!='Linux':raise RuntimeError('New model stages run only on owner cloud')
    if a.action=='dev' and a.profile!='profile':raise ValueError('Selected dev diagnostic uses original with-profile training condition')
    evaluate(a.config,a.action,a.profile,a.output)

if __name__=='__main__':main()
