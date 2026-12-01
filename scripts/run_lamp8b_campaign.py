"""Bounded12-training/32-generation LaMP GPU stage, independent from prior campaigns."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import research_lamp8b as design
import run_research_analysis as parent
from personal_llm_data.personal_data import sha
from personal_llm_data.personal_runtime import write_json
from train_lamp8b import inputs_snapshot,verify_checkpoint
from audit_lamp8b import audit,audit_evaluation
ROOT=design.ROOT
OUT=design.OUT
fresh=design.fresh
load=design.load
name=design.condition_name
digest=parent.digest

def stages():
    result=[]
    def add(label,kind,c,command,outputs):result.append(dict(name=label,kind=kind,config=str(design.config_path(c)),command=[sys.executable,'-u',*map(str,command)],outputs=list(map(str,outputs))))
    def ev(label,kind,c,action,profile,path):add(label,kind,c,['scripts/evaluate_lamp8b.py','--config',design.config_path(c),'--action',action,'--profile',profile,'--output',path,'--execute'],[path,path.with_suffix('.per_item.jsonl' if action=='dev' else '.predictions.jsonl'),path.with_suffix('.receipt.json')])
    for model in design.spec()['models']:
        for mode in design.spec()['quantizations']:
            c=design.baseline_config(model,mode)
            for profile in ('no_profile','profile'):ev('baseline_'+model+'_'+mode+'_'+profile,'base',c,'base',profile,design.baseline_path(model,mode,profile).relative_to(ROOT))
    for c in design.configs():
        label=name(c);run=Path(c['output_dir']);cfg=design.config_path(c)
        add(label+'_train','train',c,['scripts/train_lamp8b.py','--config',cfg,'--execute'],[run/'training_summary.json',run/'training_sessions.json',run/'progress.jsonl',run/'run_inputs.json',run/'adapter/adapter_model.safetensors',run/'checkpoints/checkpoint-128/personal_checkpoint_receipt.json'])
        for profile in ('no_profile','profile'):ev(label+'_'+profile,'generation',c,'adapter',profile,run/'evaluation'/(profile+'.json'))
        ev(label+'_dev','dev',c,'dev','profile',run/'evaluation/full_dev.json')
        add(label+'_audit','audit',c,['scripts/audit_lamp8b.py','--config',cfg,'--output',run/'audit.json'],[run/'audit.json'])
    if len(result)!=68:raise ValueError('Expected68 GPU/audit stages')
    return result

def inputs():
    files=[design.SPEC,ROOT/'docs/77_lamp8b_campaign_protocol.md',ROOT/'scripts/cloud/run_lamp8b_campaign.sh',OUT/'prerequisites.json',design.original.ASSETS]
    files += [ROOT/'scripts'/s for s in ('research_lamp8b.py','train_lamp8b.py','evaluate_lamp8b.py','audit_lamp8b.py','run_lamp8b_campaign.py','analyze_lamp8b_campaign.py')]
    files += list(design.DATA.glob('*.json'))+list(design.DATA.glob('*.jsonl'))+list((OUT/'configs').glob('*.json'))+[ROOT/p for p in design.spec()['frozen_parent_sha256']]
    if len(list((OUT/'configs').glob('*.json')))!=12:raise ValueError('Exactly12 generated configs required')
    return dict(files_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(files))})

def prerequisites():
    import gpu_probe_lamp8b as probe
    from run_research_followup import prior_inputs
    prior=prior_inputs()
    if prior!=probe.load(probe.CPU)['prior']:raise ValueError('Original retained source/model provenance changed')
    frozen=probe.gate();conditions=[probe.verify_condition(k,m,frozen) for k in probe.MODELS for m in probe.MODES];paths=[probe.BASE/(k+'_'+m)/'complete.json' for k in probe.MODELS for m in probe.MODES]
    return dict(prior=prior,probe_inputs=frozen,conditions=conditions,complete_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in paths})

def check():
    design.frozen_parents();rows=design.verify_prepared(design.DATA)
    if load(OUT/'prerequisites.json')!=prerequisites():raise ValueError('Four completed native GPU diagnostics changed')
    from transformers import AutoTokenizer
    from personal_llm_data.research_sft import encode_row
    from evaluate_lamp8b import render_row
    coefficients={}
    for model in design.spec()['models']:
        c=design.baseline_config(model,'none');tok=AutoTokenizer.from_pretrained(str(ROOT/c['model_name_or_path']),local_files_only=True,trust_remote_code=False)
        for split,records in rows.items():
            for row in records:
                encode_row(tok,row,model,1536,128)
                if split=='test':encode_row(tok,render_row(row,'no_profile'),model,1536,128)
        coefficients[model],_=parent.grid.projection_coefficient(ROOT/c['model_name_or_path'],c['target_modules'])
    for c in design.configs():
        if load(ROOT/design.config_path(c))!=c:raise ValueError('Canonical LaMP config changed')
    print(json.dumps(dict(status='lamp12_inputs_and_four_gpu_probes_verified_not_formal_execution',trainings=12,generations=32,dev=1500,test=1496)),flush=True);return inputs(),coefficients

def disk_guard(coefficients):
    pending=[c for c in design.configs() if not (OUT/'receipts'/(name(c)+'_audit.json')).exists()];parameters=[coefficients[c['model_key']]*16 for c in pending];required=sum(52*p for p in parameters)+52*max(parameters,default=0)+10*2**30+2**30;free=shutil.disk_usage(OUT).free
    print(json.dumps(dict(disk_free_bytes=free,pending_trainings=len(pending),required_free_bytes=required,retention='best/latest full state,12 selected adapters, no post-audit deletion',estimate_not_guarantee=True)),flush=True)
    if free<required:raise RuntimeError('Insufficient estimated disk; preserve old files, no automatic deletion')

def prepare():
    with parent.lock():
        if (OUT/'manifest.json').exists():raise ValueError('Frozen campaign exists; do not prepare again')
        design.frozen_parents();design.prepare_data();design.materialize();prior=prerequisites()
        if (OUT/'prerequisites.json').exists():
            if load(OUT/'prerequisites.json')!=prior:raise ValueError('Prepared prerequisite changed')
        else:fresh(OUT/'prerequisites.json',prior)
        _,coefficients=check();disk_guard(coefficients);print(json.dumps(dict(status='lamp12_campaign_prepared_not_started',trainings=12,generations=32,stages=68)),flush=True)

def verify_receipt(stage,receipt,current_digest):
    if receipt['command']!=stage['command'] or receipt['inputs_sha256']!=current_digest or set(receipt['outputs'])!=set(stage['outputs']):raise ValueError('Stage identity/frozen inputs changed')
    for rel,h in receipt['outputs'].items():
        if sha(ROOT/rel)!=h:raise ValueError('Recorded GPU evidence changed')

def report(current):
    for stage in stages():verify_receipt(stage,load(OUT/'receipts'/(stage['name']+'.json')),digest(current))
    records=[]
    for c in design.configs():
        r=audit(design.config_path(c))
        if load(ROOT/c['output_dir']/'audit.json')!=r:raise ValueError('Final live audit differs')
        records.append(r)
    baselines={}
    for model in design.spec()['models']:
        baselines[model]={}
        for mode in design.spec()['quantizations']:
            c=design.baseline_config(model,mode);baselines[model][mode]={p:audit_evaluation(design.config_path(c),'base',p,design.baseline_path(model,mode,p)) for p in ('no_profile','profile')}
    cells=[]
    for model in design.spec()['models']:
        for mode in design.spec()['quantizations']:
            rs=[r for r in records if r['model']==model and r['precision']==mode]
            if len(rs)!=3 or {r['seed'] for r in rs}!=set(design.spec()['training_seeds']):raise ValueError('Three complete optimization seeds required')
            cells.append(dict(model=model,precision=mode,seeds=sorted(r['seed'] for r in rs),generation={p:{k:design.summary([r['generation'][p]['quality'][k] for r in rs]) for k in ('bleu','chrf','rouge1_f','rouge2_f','rougeL_f','exact_match','empty_rate')} for p in ('no_profile','profile')},token_weighted_dev_nll=design.summary([r['selected_dev']['token_weighted_nll'] for r in rs]),resources={k:design.summary([r['resources'][k] for r in rs]) for k in ('worker_seconds_all_sessions','peak_allocated_bytes_all_sessions','peak_reserved_bytes_all_sessions')}))
    result=dict(status='complete_lamp8b_gpu_evidence_cpu_pending',audited_trainings=12,baseline_generations=8,adapter_generations=24,selected_dev_evaluations=12,stages=68,cells=cells,runs=records,baselines=baselines,protocol_sha256=sha(design.SPEC),limits=design.spec()['limits'])
    path=OUT/'gpu_results.json'
    if path.exists():
        if load(path)!=result:raise ValueError('Existing final GPU results differ')
    else:fresh(path,result)
    write_json(OUT/'execution_state.json',dict(stage=result['status'],audited_trainings=12,generations=32,selected_dev_evaluations=12,results_sha256=sha(path)));print(json.dumps(dict(status=result['status'],audited_trainings=12,generations=32)),flush=True)

def package():
    with parent.lock():
        current,_=check();report(current);archive=OUT/'dayan-lamp8b-gpu-evidence.tar.gz'
        if archive.exists():raise FileExistsError('Preserve existing export')
        paths=[OUT/'gpu_results.json',OUT/'execution_state.json',OUT/'manifest.json',OUT/'prerequisites.json',design.SPEC,design.DATA/'manifest.json']+sorted((OUT/'configs').glob('*.json'))+sorted((OUT/'receipts').glob('*.json'))+sorted((OUT/'baselines').rglob('*.json'))+sorted((OUT/'baselines').rglob('*.jsonl'))
        for c in design.configs():
            run=ROOT/c['output_dir'];paths += [run/n for n in ('audit.json','training_summary.json','run_config.json','run_inputs.json','progress.jsonl','training_sessions.json','run_status.json','adapter/adapter_config.json')];paths+=list((run/'evaluation').glob('*.json'))+list((run/'evaluation').glob('*.jsonl'))
            for cp in (run/'checkpoints').glob('checkpoint-*'):paths += [cp/n for n in ('adapter_config.json','trainer_state.json','personal_checkpoint_receipt.json')]
        paths+=sorted((OUT/'attempts').rglob('*.started.json'))+sorted((OUT/'attempts').rglob('*.finished.json'));paths=sorted(set(paths));index={p.relative_to(ROOT).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in paths};indexpath=OUT/'gpu_export_manifest.json';fresh(indexpath,dict(status='complete_gpu_export_cpu_pending',files=index))
        with tarfile.open(archive,'w:gz') as t:
            for p in paths+[indexpath]:t.add(p,arcname=p.relative_to(ROOT).as_posix())
        (OUT/(archive.name+'.sha256')).write_text(sha(archive)+'  '+archive.name+'\n',encoding='ascii');print(json.dumps(dict(archive=str(archive),sha256=sha(archive),cpu_evaluation_pending=True)))

def run(resume=False,finish_cleanup=False):
    with parent.lock():
        current,coefficients=check();current_digest=digest(current);selected=stages();expected=dict(inputs=current,inputs_sha256=current_digest,stages=selected);path=OUT/'manifest.json';previous=load(OUT/'execution_state.json') if (OUT/'execution_state.json').exists() else {}
        if path.exists():
            if not resume or load(path)!=expected:raise ValueError('Existing frozen supplement requires --resume and identical inputs')
        else:
            if resume:raise ValueError('No supplement manifest to resume')
            if any((ROOT/p).exists() for s in selected for p in s['outputs']):raise ValueError('Unreceipted old outputs exist; no adoption')
            fresh(path,expected)
        if finish_cleanup and (previous.get('stage')!='failed' or not previous.get('active_stage','').endswith('_retain')):raise ValueError('Explicit cleanup completion only for failed retention')
        disk_guard(coefficients)
        subprocess.run([sys.executable,'scripts/prepare_8b_4090.py','check'],check=True)
        if resume and (OUT/'pause.request').exists():(OUT/'pause.request').rename(OUT/f'pause.consumed.{time.time_ns()}')
        for stage in selected:
            receipt=OUT/'receipts'/(stage['name']+'.json')
            if receipt.exists():verify_receipt(stage,load(receipt),current_digest);continue
            if (OUT/'pause.request').exists():write_json(OUT/'execution_state.json',dict(stage='paused_between_stages',next_stage=stage['name']));return
            command=list(stage['command']);attempts=OUT/'attempts'/stage['name'];c=load(ROOT/stage['config']);run_path=ROOT/c['output_dir']
            if stage['kind']=='train':
                origin=OUT/'origins'/(name(c)+'.json');expected_origin=dict(config_sha256=sha(ROOT/stage['config']),run_path=c['output_dir'],inputs_sha256=current_digest)
                if origin.exists():
                    if load(origin)!=expected_origin:raise ValueError('Run ownership differs')
                else:
                    if run_path.exists() and any(run_path.iterdir()):raise ValueError('Unowned nonempty run')
                    fresh(origin,expected_origin)
            if attempts.exists():
                if stage['kind']=='retain' and finish_cleanup and previous.get('active_stage')==stage['name']:command+=['--finish-cleanup']
                elif stage['kind']=='train' and previous.get('stage')=='paused_checkpoint_verified' and previous.get('active_stage')==stage['name']:
                    checkpoint=Path(previous['checkpoint']).resolve()
                    if checkpoint.parent!=(run_path/'checkpoints').resolve():raise ValueError('Paused checkpoint outside owned run')
                    verify_checkpoint(checkpoint,inputs_snapshot(c,Path(stage['config'])));command+=['--resume-from-checkpoint',str(checkpoint)]
                else:raise ValueError('Prior incomplete/failed attempt preserved; no automatic retry')
            elif any((ROOT/p).exists() for p in stage['outputs']):raise ValueError('Unreceipted partial output exists')
            if stage['kind']=='train':disk_guard(coefficients)
            attempts.mkdir(parents=True,exist_ok=True);attempt=len(list(attempts.glob('*.started.json')))+1;started=time.monotonic()
            fresh(attempts/f'{attempt}.started.json',dict(command=command,started_unix=time.time()))
            write_json(OUT/'execution_state.json',dict(stage='running',active_stage=stage['name'],attempt=attempt,new_trainings=12,reused_trainings=0))
            print(json.dumps(dict(stage='running',active_stage=stage['name'],attempt=attempt)),flush=True)
            try:
                with (attempts/f'{attempt}.stdout.log').open('xb') as out,(attempts/f'{attempt}.stderr.log').open('xb') as err:subprocess.run(command,check=True,stdout=out,stderr=err)
                if digest(inputs())!=current_digest:raise ValueError('Frozen supplement inputs changed')
                if stage['kind']=='train':
                    status=load(run_path/'run_status.json');paused=status['stage']=='paused_checkpoint_verified'
                    if paused:
                        checkpoint=Path(status['checkpoint']);verify_checkpoint(checkpoint,inputs_snapshot(c,Path(stage['config'])));metrics=load(run_path/f"pause_metrics.{status['evidence']['step']}.json")
                    else:metrics=load(run_path/'training_summary.json')
                    fresh(attempts/f'{attempt}.finished.json',dict(status='paused' if paused else 'completed',worker_seconds=time.monotonic()-started,metrics={k:metrics[k] for k in ('elapsed_seconds_this_session','peak_allocated_bytes','peak_reserved_bytes')},inputs_sha256=current_digest))
                    if paused:write_json(OUT/'execution_state.json',dict(stage='paused_checkpoint_verified',active_stage=stage['name'],checkpoint=str(checkpoint)));return
                    session_files=sorted(attempts.glob('*.finished.json'),key=lambda p:int(p.name.split('.')[0]));sessions=[load(p) for p in session_files]
                    if len(session_files)!=len(list(attempts.glob('*.started.json'))) or any(s['inputs_sha256']!=current_digest for s in sessions):raise ValueError('Incomplete session history')
                    fresh(run_path/'training_sessions.json',dict(files_sha256={str(p.relative_to(ROOT)):sha(p) for p in session_files},sessions=sessions))
                fresh(receipt,dict(command=stage['command'],executed_command=command,inputs_sha256=current_digest,elapsed_seconds_this_attempt=time.monotonic()-started,outputs={p:sha(ROOT/p) for p in stage['outputs']}))
            except BaseException:
                fresh(attempts/f'{attempt}.failed.json',dict(status='failed_preserved',elapsed_seconds=time.monotonic()-started));write_json(OUT/'execution_state.json',dict(stage='failed',active_stage=stage['name'],attempt=attempt));raise
        report(current)

def pause():
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'pause.request').exists():fresh(OUT/'pause.request',dict(requested_unix=time.time()))
    print('Pause requested. Wait for verified checkpoint/between-stage status AND process exit; the current full1496 generation/dev condition finishes first.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['plan','prepare','check','run','report','pause','package'],nargs='?',default='plan');p.add_argument('--resume',action='store_true');a=p.parse_args();os.chdir(ROOT)
    if a.action=='plan':print(json.dumps(dict(executable=False,trainings=12,baseline_generations=8,adapter_generations=24,selected_full_dev=12,stages=68,cpu_evaluation_pending_after_gpu=True)));return
    if platform.system()!='Linux':raise RuntimeError('Owner Linux4090 only; local work is CPU analysis')
    if a.action=='pause':pause()
    elif a.action=='prepare':prepare()
    elif a.action=='run':run(a.resume)
    elif a.action=='package':package()
    else:
        with parent.lock():
            current,_=check()
            if a.action=='report':report(current)

if __name__=='__main__':main()
