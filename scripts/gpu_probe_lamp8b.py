"""LaMP native-input GPU diagnostics; four serial save/restore pairs, no formal training."""
import argparse
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from personal_llm_data.personal_data import read_rows,sha
from personal_llm_data.personal_runtime import gpu_guard,write_json
from personal_llm_data.research_sft import encode_row
from deploy_research_models import catalog,backend
import run_research_analysis as parent
import prepare_lamp8b_followup as data
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/lamp8b_followup_v1/gpu_probe_v1'
CPU=ROOT/'experiments/lamp8b_followup_v1/native_budget_v1.json'
DATA=data.DATA/'train_500.jsonl'
SPEC=ROOT/'configs/lamp8b_followup_v1/protocol.json'
MODELS=('qwen3_8b','mistral7b')
MODES=('none','nf4')

def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save_new(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False)

def validate_native(report,spec):
    if report['status']!='cpu_inventory_only_gpu_unverified' or report['training_ready'] is not False or set(report['models'])!=set(MODELS):raise ValueError('Complete two-backbone native CPU inventory required')
    if report['data_sha256']!=load(data.ASSETS)['files_sha256']:raise ValueError('Original LaMP data identities differ')
    for key,m in report['models'].items():
        if m['issues']:raise ValueError('Unresolved native contract issue')
        for split,n in [('train',500),('dev',1500),('test',1496)]:
            s=m['splits'][split]
            if s['expected']!=n or s['checked']!=n or s['fits_context'].get(str(spec['max_length']))!=n or s['fits_target'].get(str(spec['max_new_tokens']))!=n:raise ValueError('Full native sequence/target coverage missing')
            if s['max_sequence']>spec['max_length'] or s['max_prompt']+spec['max_new_tokens']>spec['max_length'] or s['max_target']>spec['max_new_tokens']:raise ValueError('Untruncated generation/training budget not met')

def gate():
    spec=load(SPEC);data.verify_data()
    if (spec['models'],spec['quantizations'],spec['rank'],spec['alpha'],spec['max_length'],spec['max_new_tokens'])!=(list(MODELS),list(MODES),16,32,1536,128):raise ValueError('Fixed LaMP diagnostic recipe changed')
    if sha(CPU)!=spec['native_budget_sha256']:raise ValueError('Native CPU report changed; do not silently adopt')
    report=load(CPU);validate_native(report,spec)
    paths=[SPEC,CPU,data.ASSETS,ROOT/'results/lamp8b_native_budget.json',Path(__file__),ROOT/'scripts/prepare_lamp8b_followup.py',ROOT/'scripts/cloud/gpu_probe_lamp8b.sh',ROOT/'docs/76_lamp8b_probe_protocol.md',ROOT/'scripts/prepare_8b_4090.py',ROOT/'scripts/deploy_research_models.py',ROOT/'configs/research_models.json',ROOT/'src/personal_llm_data/research_sft.py',ROOT/'src/personal_llm_data/research_chat.py',ROOT/'src/personal_llm_data/model_loading.py',ROOT/'src/personal_llm_data/personal_runtime.py']
    paths += [data.DATA/name for name in data.FILES]
    for key in MODELS:paths += [ROOT/'experiments/cloud_8b_4090/assets'/(key+suffix) for suffix in ('.json','.verified.json')]
    return dict(python=platform.python_version(),files_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in paths},packages={p:version(p) for p in ('torch','transformers','peft','accelerate','bitsandbytes','sentencepiece','protobuf','tokenizers','numpy')})

def supervised_ids(tokenizer,row,key):
    s=load(SPEC);encoded,prompt=encode_row(tokenizer,row,key,s['max_length'],s['max_new_tokens']);return encoded['input_ids'],encoded['labels'],prompt

def selected_rows(tokenizer,key):
    rows=read_rows(DATA)
    if len(rows)!=500 or len({r['id'] for r in rows})!=500:raise ValueError('Full original500 train records required')
    encoded=[(row,supervised_ids(tokenizer,row,key)) for row in rows];s=load(CPU)['models'][key]['splits']['train']
    actual=(max(len(e[0]) for _,e in encoded),max(len(e[2]) for _,e in encoded),max(len(e[0])-len(e[2]) for _,e in encoded))
    if actual!=(s['max_sequence'],s['max_prompt'],s['max_target']):raise ValueError('Current native training lengths differ from CPU report')
    return [row for row,_ in sorted(encoded,key=lambda item:(-len(item[1][0]),str(item[0]['id'])))[:2]]

def worker(key,mode,phase):
    directory=BASE/(key+'_'+mode);frozen=load(directory/'inputs.json')
    if gate()!=frozen:raise ValueError('Frozen probe inputs differ')
    backend().assets(key)
    # GPU imports only in the worker, released when this process exits.
    import torch
    import numpy as np
    import random
    from transformers import AutoTokenizer,set_seed
    from peft import LoraConfig,get_peft_model,PeftModel,prepare_model_for_kbit_training
    from personal_llm_data.model_loading import load_causal_model
    with gpu_guard(ROOT):
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or torch.cuda.get_device_name(0)!='NVIDIA GeForce RTX 4090' or not torch.cuda.is_bf16_supported():raise RuntimeError('Expected single BF16 RTX4090')
        torch.cuda.reset_peak_memory_stats();set_seed(20261201)
        spec=catalog()['models'][key];model_path=ROOT/spec['directory']
        tokenizer=AutoTokenizer.from_pretrained(str(model_path),local_files_only=True,trust_remote_code=False)
        rows=selected_rows(tokenizer,key)
        if len(rows)!=2:raise ValueError('Real training rows required')
        encodings=[supervised_ids(tokenizer,row,key) for row in rows]
        base=load_causal_model(str(model_path),mode);base.config.use_cache=False
        if mode=='none':
            base.to('cuda');base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        else:base=prepare_model_for_kbit_training(base,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False})
        adapter=directory/'adapter'
        if phase=='train':
            names=[n for n,_ in base.named_modules()]
            if not all(any(n.rsplit('.',1)[-1]==leaf for n in names) for leaf in spec['lora_projections']):raise ValueError('Missing projection')
            model=get_peft_model(base,LoraConfig(task_type='CAUSAL_LM',r=16,lora_alpha=32,lora_dropout=0.05,bias='none',target_modules=spec['lora_projections']))
        else:
            receipt=load(directory/'train_receipt.json')
            for name,h in receipt['files_sha256'].items():
                if sha(directory/name)!=h:raise ValueError('Saved probe state changed')
            model=PeftModel.from_pretrained(base,str(adapter),is_trainable=True)
        params=[p for p in model.parameters() if p.requires_grad]
        optimizer=torch.optim.AdamW(params,lr=1e-4,weight_decay=.01)
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:1.0)
        if phase=='restore':
            optimizer.load_state_dict(torch.load(directory/'optimizer.pt',map_location='cuda',weights_only=True));scheduler.load_state_dict(torch.load(directory/'scheduler.pt',weights_only=True))
            if len(optimizer.state)==0 or any(int(state['step'].item())!=1 for state in optimizer.state.values()):raise ValueError('Optimizer step1 state missing')
            rng=torch.load(directory/'rng.pt',weights_only=True);torch.set_rng_state(rng['cpu']);torch.cuda.set_rng_state_all(rng['cuda'])
            state=load(directory/'python_numpy_rng.json')
            def tuples(v):return tuple(tuples(x) for x in v) if isinstance(v,list) else v
            random.setstate(tuples(state['python']))
            ns=state['numpy'];np.random.set_state((ns[0],np.array(ns[1],dtype='uint32'),ns[2],ns[3],ns[4]))
        model.train();optimizer.zero_grad();losses=[]
        for ids,labels,_ in encodings:
            batch=dict(input_ids=torch.tensor([ids],device='cuda'),attention_mask=torch.ones((1,len(ids)),dtype=torch.long,device='cuda'),labels=torch.tensor([labels],device='cuda'))
            loss=model(**batch).loss
            if not torch.isfinite(loss):raise ValueError('Nonfinite real-data loss')
            losses.append(float(loss.detach()));(loss/len(encodings)).backward()
        if not any(p.grad is not None and torch.count_nonzero(p.grad).item()>0 for p in params):raise ValueError('No adapter gradient')
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in params):raise ValueError('Nonfinite gradient')
        optimizer.step();scheduler.step();optimizer.zero_grad();torch.cuda.synchronize()
        if phase=='train':
            model.save_pretrained(adapter,safe_serialization=True)
            torch.save(optimizer.state_dict(),directory/'optimizer.pt');torch.save(scheduler.state_dict(),directory/'scheduler.pt')
            torch.save(dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()),directory/'rng.pt')
            ns=np.random.get_state();save_new(directory/'python_numpy_rng.json',dict(python=random.getstate(),numpy=[ns[0],ns[1].tolist(),ns[2],ns[3],ns[4]]))
            save_new(directory/'trainer_state.json',dict(global_step=1,diagnostic_only=True,source_ids=[r['id'] for r in rows]))
            files=list(adapter.glob('*'))+[directory/n for n in ('optimizer.pt','scheduler.pt','rng.pt','python_numpy_rng.json','trainer_state.json')]
            save_new(directory/'train_receipt.json',dict(status='probe_step1_saved',losses=losses,files_sha256={str(p.relative_to(directory)):sha(p) for p in files if p.is_file()},trainable_parameters=sum(p.numel() for p in params),native_train_lengths=[len(e[0]) for e in encodings],selection='two_longest_native_train_sequences_tie_id',peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        else:
            if any(int(s['step'].item())!=2 for s in optimizer.state.values()):raise ValueError('Restored optimizer did not advance to step2')
            model.eval();model.config.use_cache=True;prompt=encodings[0][2];generation=model.generate(input_ids=torch.tensor([prompt],device='cuda'),attention_mask=torch.ones((1,len(prompt)),dtype=torch.long,device='cuda'),max_new_tokens=128,do_sample=False,pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
            prediction=tokenizer.decode(generation[0,len(prompt):],skip_special_tokens=True)
            save_new(directory/'generation_probe.json',dict(source_id=rows[0]['id'],prediction=prediction,diagnostic_only=True,not_test_score=True,generated_tokens=int(generation.shape[1]-len(prompt)),max_new_tokens=128,source_scope='real_train_only'))
            save_new(directory/'restore_receipt.json',dict(status='probe_restored_step2_and_generation_completed',losses=losses,generation_sha256=sha(directory/'generation_probe.json'),peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),not_uninterrupted_equivalence_test=True))
        if gate()!=frozen:raise ValueError('Probe inputs changed during GPU work')


def verify_condition(key,mode,current):
    if key not in MODELS or mode not in MODES:raise ValueError('Unknown diagnostic condition')
    directory=BASE/(key+'_'+mode);complete=load(directory/'complete.json')
    if complete['status']!='lamp_diagnostic_pair_completed' or complete['inputs']!=current:raise ValueError('Missing/stale diagnostic completion')
    for phase in ('train','restore'):
        if sha(directory/(phase+'_receipt.json'))!=complete[phase+'_receipt_sha256']:raise ValueError('Diagnostic receipt changed')
    train=load(directory/'train_receipt.json');restore=load(directory/'restore_receipt.json')
    if train['status']!='probe_step1_saved' or restore['status']!='probe_restored_step2_and_generation_completed':raise ValueError('Full diagnostic steps not completed')
    required={'adapter/adapter_model.safetensors','adapter/adapter_config.json','optimizer.pt','scheduler.pt','rng.pt','python_numpy_rng.json','trainer_state.json'}
    if not required.issubset(train['files_sha256']):raise ValueError('Saved diagnostic optimizer/scheduler/RNG/adapter inventory incomplete')
    adapter_config=load(directory/'adapter/adapter_config.json')
    if (adapter_config.get('r'),adapter_config.get('lora_alpha'),adapter_config.get('task_type'))!=(16,32,'CAUSAL_LM') or set(adapter_config.get('target_modules',[]))!=set(catalog()['models'][key]['lora_projections']):raise ValueError('Wrong diagnostic adapter recipe')
    if len(train['native_train_lengths'])!=2 or any(n>1536 or n<=0 for n in train['native_train_lengths']):raise ValueError('Invalid native training length evidence')
    if train['native_train_lengths'][0]!=load(ROOT/'results/lamp8b_native_budget.json')['models'][key]['splits']['train']['max_sequence']:raise ValueError('Longest real training row not probed')
    for receipt in (train,restore):
        if len(receipt['losses'])!=2 or any(not math.isfinite(v) for v in receipt['losses']) or any(not math.isfinite(receipt[k]) or receipt[k]<0 for k in ('peak_allocated_bytes','peak_reserved_bytes')):raise ValueError('Nonfinite/incomplete diagnostic loss/resource evidence')
    for name,h in train['files_sha256'].items():
        p=(directory/name).resolve()
        if not p.is_relative_to(directory.resolve()) or sha(p)!=h:raise ValueError('Diagnostic saved state changed')
    if sha(directory/'generation_probe.json')!=restore['generation_sha256']:raise ValueError('Diagnostic generation changed')
    generation=load(directory/'generation_probe.json')
    if not generation['diagnostic_only'] or not generation['not_test_score'] or generation['source_scope']!='real_train_only' or generation['max_new_tokens']!=128 or not 1<=generation['generated_tokens']<=128:raise ValueError('Generation diagnostic scope/budget differs')
    if load(directory/'trainer_state.json')['global_step']!=1:raise ValueError('Saved optimizer/trainer step mismatch')
    return dict(model=key,precision=mode,peak_allocated_gib=max(train['peak_allocated_bytes'],restore['peak_allocated_bytes'])/2**30)

def verify_all():
    with parent.lock():
        from run_research_followup import prior_inputs
        if prior_inputs()!=load(CPU)['prior']:raise ValueError('Original model/evidence bytes changed')
        current=gate();values=[verify_condition(k,m,current) for k in MODELS for m in MODES]
        print(json.dumps(dict(status='four_lamp_diagnostic_receipts_verified_not_formal_training',conditions=values,training_ready=False)))

def batch(keys,modes):
    from run_research_followup import prior_inputs
    with parent.lock():
        if prior_inputs()!=load(CPU)['prior']:raise ValueError('Original source audit provenance changed')
        current=gate();BASE.mkdir(parents=True,exist_ok=True);required=10*2**30+len(keys)*len(modes)*2*2**30
        if shutil.disk_usage(BASE).free<required:raise RuntimeError('Insufficient estimated free disk for diagnostic states; preserve old evidence')
        for key in keys:
            for mode in modes:
                if (BASE/(key+'_'+mode)).exists():raise FileExistsError('Preserve previous diagnostic; use verify for completed evidence, no automatic retry')
        subprocess.run([sys.executable,'scripts/prepare_8b_4090.py','check'],check=True)
        for key in keys:
            for mode in modes:
                directory=BASE/(key+'_'+mode);directory.mkdir();save_new(directory/'inputs.json',current)
                for phase in ('train','restore'):
                    write_json(BASE/'execution_state.json',dict(status='running_lamp_gpu_diagnostic',model=key,precision=mode,phase=phase))
                    try:
                        with (directory/(phase+'.stdout.log')).open('xb') as out,(directory/(phase+'.stderr.log')).open('xb') as err:subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'worker','--model',key,'--mode',mode,'--phase',phase,'--execute'],stdout=out,stderr=err,check=True)
                    except BaseException:
                        write_json(BASE/'execution_state.json',dict(status='failed_preserved_no_auto_retry',model=key,precision=mode,phase=phase));raise
                save_new(directory/'complete.json',dict(status='lamp_diagnostic_pair_completed',inputs=current,train_receipt_sha256=sha(directory/'train_receipt.json'),restore_receipt_sha256=sha(directory/'restore_receipt.json')));verify_condition(key,mode,current)
        write_json(BASE/'execution_state.json',dict(status='selected_lamp_gpu_diagnostics_complete_not_formal_training',models=keys,modes=modes,all_conditions=keys==list(MODELS) and modes==list(MODES),training_ready=False));print(json.dumps(load(BASE/'execution_state.json')))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['plan','run','verify','worker'],nargs='?',default='plan');p.add_argument('--execute',action='store_true');p.add_argument('--model',choices=MODELS);p.add_argument('--mode',choices=MODES);p.add_argument('--phase',choices=['train','restore']);a=p.parse_args();os.chdir(ROOT)
    if a.action=='plan' or (a.action in ('run','worker') and not a.execute):print(json.dumps(dict(executable=False,conditions=[k+'_'+m for k in MODELS for m in MODES],source='two longest native real training sequences per model; diagnostic step1 then fresh-process restore/step2 and generation128',max_length=1536,max_new_tokens=128,not_formal_training=True)));return
    if platform.system()!='Linux':raise RuntimeError('Owner Linux4090 diagnostics only')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='0')
    if a.action=='verify':verify_all()
    elif a.action=='worker':
        if not all((a.model,a.mode,a.phase)):p.error('Worker requires explicit model/mode/phase')
        worker(a.model,a.mode,a.phase)
    else:batch([a.model] if a.model else list(MODELS),[a.mode] if a.mode else list(MODES))

if __name__=='__main__':main()
