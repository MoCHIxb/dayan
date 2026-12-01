"""Finite six-generation follow-up; existing training and original scores remain immutable."""
import argparse
from collections import Counter
import copy
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import tarfile
import time
from personal_llm_data.banking77 import LABELS,SYSTEM,score_intents
from personal_llm_data.classification import parse_label
from personal_llm_data.personal_data import read_rows,sha
from personal_llm_data.personal_runtime import write_json,gpu_guard
import run_research_analysis as parent
import research_sample_size as samples
import analyze_cloud_evidence as evidence
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/research_followup_v1'
SPEC=ROOT/'configs/research_followup_v1/protocol.json'
load=parent.load
fresh=parent.fresh

def require(ok,message):
    if not ok:raise ValueError(message)

def selection(train):
    """Two disjoint, class-balanced sets, excluding the original first-ten demos."""
    require(len(train)==500 and len({r['id'] for r in train})==500,'Original500 required')
    excluded={r['id'] for r in train[:10]};pools={lab:[r for r in train if r['intent']==lab and r['id'] not in excluded] for lab in LABELS};chosen=[]
    for seed in load(SPEC)['demonstration_selection_seeds']:
        rng=random.Random(seed);current=[]
        for lab in LABELS:
            eligible=sorted(pools[lab],key=lambda r:r['id']);require(bool(eligible),'No distinct training demonstration');row=rng.choice(eligible);current.append(row);pools[lab]=[r for r in pools[lab] if r['id']!=row['id']]
        chosen.append(current)
    return chosen

def prompted(test,demonstrations):
    require(Counter(r['intent'] for r in demonstrations)==Counter({lab:1 for lab in LABELS}),'One example per class required')
    text='\n'.join(json.dumps(dict(customer_message=json.loads(r['messages'][-2]['content'])['user_request'],label=r['intent']),ensure_ascii=False) for r in demonstrations)
    rows=copy.deepcopy(test)
    for r in rows:r['messages'][0]['content']=SYSTEM+'\nExamples from the training set:\n'+text
    return rows

def latest_analysis():
    found=[]
    for p in (ROOT/'experiments/cloud_analysis_v1').glob('*/audit.json'):
        a=load(p)
        if a.get('status')=='complete_read_only_cpu_analysis' and a.get('scope')=='all':found.append(p.parent)
    require(bool(found),'First run the completed all-scope cloud CPU evidence audit')
    return sorted(found)[-1]

def prior_inputs():
    d=latest_analysis();a=load(d/'audit.json');require(a['analysis_code_sha256']==sha(ROOT/'scripts/analyze_cloud_evidence.py'),'Prior audit tool differs')
    inventory=load(d/'source_inventory.json');reader=evidence.Reader(ROOT)
    require(len(inventory)==a['source_files_hashed'],'Prior source inventory incomplete')
    for rel,value in inventory.items():reader.expect(reader.path(rel),value['sha256'])
    reader.stable()
    return dict(directory=str(d.relative_to(ROOT)),audit_sha256=sha(d/'audit.json'),source_inventory_sha256=sha(d/'source_inventory.json'),main_sha256=sha(d/'main_results_verified.json'),sample_sha256=sha(d/'sample_size_results_verified.json'))

def data_sets():
    rows=samples.source_rows();return [(i,prompted(rows['test'],demo),[r['id'] for r in demo]) for i,demo in enumerate(selection(rows['train']),1)]

def bindings(prior):
    files=[SPEC,Path(__file__),ROOT/'scripts/cloud/run_research_followup.sh',ROOT/'scripts/analyze_followup_statistics.py',ROOT/'docs/73_followup_execution.md']+sorted((OUT/'data').glob('*.jsonl'))+[OUT/'demonstration_manifest.json']
    return dict(prior=prior,files_sha256={str(p.relative_to(ROOT)):sha(p) for p in files},original=parent.inputs())

def verify_data():
    manifest=load(OUT/'demonstration_manifest.json');expected=[]
    for i,rows,ids in data_sets():
        p=OUT/'data'/f'set{i}.jsonl';require(read_rows(p)==rows,'New demonstration data changed');expected.append(dict(set=i,example_ids=ids,source_sha256=sha(p),records=400))
    require(manifest==dict(sets=expected,train_source_sha256=sha(ROOT/samples.spec()['source_data']/'train.jsonl'),synthetic_records=0),'Demonstration provenance changed')

def prepare():
    require(not (OUT/'manifest.json').exists(),'Already frozen; use run/resume without re-preparing')
    prior=prior_inputs();(OUT/'data').mkdir(parents=True,exist_ok=True);entries=[]
    for i,rows,ids in data_sets():
        p=OUT/'data'/f'set{i}.jsonl';payload=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
        if p.exists():require(p.read_text(encoding='utf-8')==payload,'Preserve mismatched prepared data')
        else:
            with p.open('x',encoding='utf-8',newline='\n') as f:f.write(payload)
        entries.append(dict(set=i,example_ids=ids,source_sha256=sha(p),records=400))
    m=dict(sets=entries,train_source_sha256=sha(ROOT/samples.spec()['source_data']/'train.jsonl'),synthetic_records=0)
    if (OUT/'demonstration_manifest.json').exists():require(load(OUT/'demonstration_manifest.json')==m,'Preserve previous manifest')
    else:fresh(OUT/'demonstration_manifest.json',m)
    from transformers import AutoTokenizer
    from personal_llm_data.research_sft import encode_row
    for model in load(SPEC)['models']:
        cfg=parent.representative(model,'none');tok=AutoTokenizer.from_pretrained(str(ROOT/cfg['model_name_or_path']),local_files_only=True,trust_remote_code=False)
        for _,rows,_ in data_sets():
            for row in rows:encode_row(tok,row,model,1536,64)
    verify_data();fresh(OUT/'manifest.json',bindings(prior));write_json(OUT/'execution_state.json',dict(stage='prepared_not_gpu_executed',generations=6))
    print(json.dumps(dict(status='followup_six_generations_prepared_not_started',training_runs=0,generations=6)))

def validate_frozen():
    verify_data();prior=prior_inputs();require(load(OUT/'manifest.json')==bindings(prior),'Frozen follow-up inputs changed');return sha(OUT/'manifest.json')

def evaluate(model,demo):
    from train_research_grid import inputs_snapshot
    from personal_llm_data.research_sft import encode_row
    cfg=parent.representative(model,'none');cfg_path=ROOT/parent.grid.config_path(cfg);require(load(cfg_path)==cfg,'Original canonical config differs');snapshot=inputs_snapshot(cfg,cfg_path);source=OUT/'data'/f'set{demo}.jsonl';rows=read_rows(source);source_sha=sha(source)
    path=OUT/'generations'/f'{model}_set{demo}.json';partial=path.with_suffix('.partial.jsonl');pred=path.with_suffix('.predictions.jsonl');receipt=path.with_suffix('.receipt.json')
    require(not any(p.exists() for p in (path,partial,pred,receipt)),'Generation evidence exists; no automatic retry');path.parent.mkdir(parents=True,exist_ok=True)
    import torch
    from transformers import AutoTokenizer
    from personal_llm_data.model_loading import load_causal_model
    with gpu_guard(ROOT):
        require(torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)=='NVIDIA GeForce RTX 4090','Owner single4090 required')
        tok=AutoTokenizer.from_pretrained(str(ROOT/cfg['model_name_or_path']),local_files_only=True,trust_remote_code=False);encoded=[encode_row(tok,r,model,1536,64)[1] for r in rows]
        torch.cuda.reset_peak_memory_stats();start=time.monotonic();net=load_causal_model(str(ROOT/cfg['model_name_or_path']),'none').to('cuda');net.eval();torch.cuda.synchronize();load_seconds=time.monotonic()-start
        eos=net.generation_config.eos_token_id;eos=[eos] if isinstance(eos,int) else list(eos or [])
        if tok.eos_token_id not in eos:eos.append(tok.eos_token_id)
        start=time.monotonic();tokens=0;predictions=[]
        with partial.open('x',encoding='utf-8') as f,torch.inference_mode():
            for i,(r,prompt) in enumerate(zip(rows,encoded),1):
                ids=torch.tensor([prompt],device='cuda');out=net.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=64,do_sample=False,eos_token_id=eos,pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)[0,len(prompt):];tokens+=len(out)
                item=dict(id=r['id'],reference=r['messages'][-1]['content'],prediction=tok.decode(out,skip_special_tokens=True).strip());predictions.append(item);f.write(json.dumps(item,ensure_ascii=False)+'\n');f.flush()
                if i%20==0:print(json.dumps(dict(model=model,set=demo,completed=i,total=400)),flush=True)
        torch.cuda.synchronize();seconds=time.monotonic()-start;resources=dict(load_seconds=load_seconds,generation_seconds=seconds,generated_tokens=tokens,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
    require(sha(source)==source_sha and inputs_snapshot(cfg,cfg_path)==snapshot,'Input identity changed during generation');quality=score_intents(rows,predictions);partial.rename(pred)
    fresh(path,dict(condition=f'fewshot_set{demo}',quality=quality,resources=resources));fresh(receipt,dict(inputs=snapshot,source_sha256=source_sha,predictions_sha256=sha(pred),metrics_sha256=sha(path),script_sha256=sha(Path(__file__))))

def patterns(records,left,right):
    require(len(left)==len(right)==5,'Five optimization seeds required');counts=Counter()
    for prediction in left+right:score_intents(records,prediction)
    for i,row in enumerate(records):
        truth=LABELS.index(parse_label(row['messages'][-1]['content'],LABELS));values=[]
        for prediction in left+right:
            label=parse_label(prediction[i]['prediction'],LABELS);values.append(LABELS.index(label) if label is not None else len(LABELS))
        counts[(truth,*values)]+=1
    return [dict(values=list(k),count=v) for k,v in sorted(counts.items())]

def export_statistics():
    manifest=load(OUT/'manifest.json');prior=ROOT/manifest['prior']['directory'];inventory=load(prior/'source_inventory.json');reader=evidence.Reader(ROOT);test=read_rows(ROOT/samples.spec()['source_data']/'test.jsonl');comparisons=[];summary=[]
    def old(p):
        rel=Path(p).as_posix();require(rel in inventory,'Prediction missing from prior audit inventory');reader.expect(ROOT/p,inventory[rel]['sha256']);return read_rows(ROOT/p)
    def adapter(model,mode,n=500):
        values=[]
        for seed in load(SPEC)['training_seeds']:
            cfg=parent.grid.config(model,mode,16,32,seed) if n==500 else samples.canonical_config(model,n,seed)
            values.append(old(Path(cfg['output_dir'])/'evaluation/adapter.predictions.jsonl'))
        return values
    def add(model,name,left,right):comparisons.append(dict(model=model,comparison=name,patterns=patterns(test,left,right)))
    for model in load(SPEC)['models']:
        bf=adapter(model,'none');original=old(parent.baseline_path(model,'none','fewshot').with_suffix('.predictions.jsonl'))
        for mode in ('nf4','int8'):add(model,mode+'_minus_bf16',adapter(model,mode),bf)
        add(model,'bf16_minus_original_fewshot',bf,[original]*5)
        for n in (50,100,200):add(model,f'n{n}_minus_n500',adapter(model,'none',n),bf)
        qualities=[score_intents(test,original)]
        for demo in (1,2):
            p=OUT/'generations'/f'{model}_set{demo}.json';rec=load(p.with_suffix('.receipt.json'));require(rec['script_sha256']==sha(Path(__file__)),'Worker script changed');reader.expect(p.with_suffix('.predictions.jsonl'),rec['predictions_sha256']);reader.expect(p,rec['metrics_sha256']);require(rec['source_sha256']==sha(OUT/'data'/f'set{demo}.jsonl'),'Demo source changed');pred=read_rows(p.with_suffix('.predictions.jsonl'));q=score_intents(test,pred);require(q==load(p)['quality'],'New400 score changed');qualities.append(q);add(model,f'bf16_minus_fewshot_set{demo}',bf,[pred]*5)
        summary.append(dict(model=model,fewshot_sets_quality=qualities))
    reader.stable();require(len(comparisons)==24,'Expected24 predeclared comparisons');target=OUT/'export';target.mkdir(exist_ok=False)
    fresh(target/'paired_patterns.json',dict(protocol=load(SPEC),test_records=400,classes=list(LABELS),comparisons=comparisons,interpretation='Private aggregate joint label patterns; no text or IDs. Shared stratified test bootstrap across five fixed trained seeds, not seed resampling; exploratory after observed test scores.'))
    fresh(target/'fewshot_summary.json',summary);fresh(target/'provenance.json',dict(manifest_sha256=sha(OUT/'manifest.json'),prior=manifest['prior'],new_receipts_sha256={p.name:sha(p) for p in (OUT/'generations').glob('*.receipt.json')}))
    archive=OUT/'dayan-followup-statistics.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for p in sorted(target.iterdir()):tar.add(p,arcname=p.name)
    (OUT/(archive.name+'.sha256')).write_text(sha(archive)+'  '+archive.name+'\n',encoding='ascii');write_json(OUT/'execution_state.json',dict(stage='complete_six_fewshot_and_statistics_export_verified',generations=6,comparisons=24,archive_sha256=sha(archive)))
    print(json.dumps(dict(status='complete_six_fewshot_and_statistics_export_verified',archive=str(archive),sha256=sha(archive))))

def run(resume):
    frozen=validate_frozen();state=load(OUT/'execution_state.json')['stage']
    if state.startswith('complete_'):raise ValueError('Already complete; preserve results')
    require(state in (('paused_between_generations',) if resume else ('prepared_not_gpu_executed',)),'Only initial prepared or verified paused state may run; failures require diagnosis')
    pause=OUT/'pause.request'
    if resume and pause.exists():pause.rename(OUT/f'pause.consumed.{time.time_ns()}')
    try:
        for model in load(SPEC)['models']:
            for demo in (1,2):
                name=f'{model}_set{demo}';stage=OUT/'receipts'/(name+'.json');path=OUT/'generations'/(name+'.json')
                if stage.exists():
                    r=load(stage);require(r['manifest_sha256']==frozen,'Frozen inputs differ')
                    for rel,digest in r['outputs'].items():require(sha(ROOT/rel)==digest,'Completed stage evidence changed')
                    continue
                if pause.exists():write_json(OUT/'execution_state.json',dict(stage='paused_between_generations',next=name));return
                write_json(OUT/'execution_state.json',dict(stage='running',active_stage=name));logs=OUT/'attempts'/name;logs.mkdir(parents=True,exist_ok=False)
                command=[sys.executable,'-u',str(Path(__file__)),'worker','--model',model,'--demo',str(demo),'--execute']
                with (logs/'stdout.log').open('x') as out,(logs/'stderr.log').open('x') as err:result=subprocess.run(command,cwd=ROOT,stdout=out,stderr=err)
                require(result.returncode==0,'Generation failed; inspect preserved attempt logs, do not retry automatically')
                rec=load(path.with_suffix('.receipt.json'));require(rec['script_sha256']==sha(Path(__file__)),'Worker identity changed');score=score_intents(read_rows(OUT/'data'/f'set{demo}.jsonl'),read_rows(path.with_suffix('.predictions.jsonl')));require(score==load(path)['quality'],'Independent score mismatch')
                fresh(stage,dict(manifest_sha256=frozen,command=command,outputs={str(p.relative_to(ROOT)):sha(p) for p in (path,path.with_suffix('.receipt.json'),path.with_suffix('.predictions.jsonl'))}))
        if pause.exists():write_json(OUT/'execution_state.json',dict(stage='paused_between_generations',next='export'));return
        require(sha(OUT/'manifest.json')==frozen,'Manifest changed');verify_data();export_statistics()
    except BaseException as e:
        fresh(OUT/'failure.json',dict(error_type=type(e).__name__,message=str(e)));write_json(OUT/'execution_state.json',dict(stage='failed_preserved'));raise

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['plan','prepare','run','pause','worker']);p.add_argument('--resume',action='store_true');p.add_argument('--model',choices=['qwen3_8b','mistral7b','phi4mini']);p.add_argument('--demo',type=int,choices=[1,2]);p.add_argument('--execute',action='store_true');a=p.parse_args();os.chdir(ROOT)
    if a.action=='plan':print(json.dumps(dict(executable=False,training_runs=0,new_generations=6,test_records_each=400,paired_comparisons=24,local_statistics_after_download=True)));return
    if a.action=='worker' and not a.execute:print(json.dumps(dict(executable=False,model=a.model,set=a.demo)));return
    require(platform.system()=='Linux','Explicit cloud execution only; local work is CPU analysis')
    if a.action=='pause':require((OUT/'manifest.json').exists(),'No prepared follow-up');fresh(OUT/'pause.request',dict(time=time.time()));print('Pause requested; wait for full400 generation and process exit.');return
    if a.action=='worker':require(a.model and a.demo,'Worker condition required');evaluate(a.model,a.demo);return
    with parent.lock():
        if a.action=='prepare':prepare()
        else:run(a.resume)

if __name__=='__main__':main()
