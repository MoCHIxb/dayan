"""Finite45-run BF16 sample-size supplement with15 audited500-record reuses."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import research_sample_size as design
import run_research_analysis as parent
from personal_llm_data.personal_data import sha
from personal_llm_data.personal_runtime import write_json
from train_research_samples import inputs_snapshot,verify_checkpoint
from compact_research_samples import audit_retained_or_live,verify_deleted_output
ROOT=design.ROOT
OUT=ROOT/'experiments/research_sample_size_v1'
DATA=ROOT/'data/processed/research_sample_size_v1'
fresh=design.fresh
load=design.load
name=design.condition_name
digest=parent.digest


def stages():
    result=[]
    for c in design.configs():
        cfg=design.config_path(c);run=Path(c['output_dir']);evaluation=run/'evaluation/adapter.json';label=name(c)
        def add(suffix,command,outputs):result.append(dict(name=label+'_'+suffix,kind=suffix,config=str(cfg),command=[sys.executable,'-u',*map(str,command)],outputs=list(map(str,outputs))))
        add('train',['scripts/train_research_samples.py','--config',cfg,'--execute'],[run/'training_summary.json',run/'training_sessions.json',run/'progress.jsonl',run/'run_inputs.json',run/'adapter/adapter_model.safetensors',run/'checkpoints/checkpoint-128/personal_checkpoint_receipt.json'])
        add('test',['scripts/evaluate_research_samples.py','--config',cfg,'--condition','adapter','--output',evaluation,'--execute'],[evaluation,evaluation.with_suffix('.predictions.jsonl'),evaluation.with_suffix('.receipt.json')])
        add('audit',['scripts/audit_research_samples.py','--config',cfg,'--output',run/'audit.json'],[run/'audit.json'])
        add('retain',['scripts/compact_research_samples.py','--config',cfg,'--execute'],[run/'retention/plan.json',run/'retention/complete.json'])
    return result


def verify_parent_reuse():
    original=parent.load(parent.OUT/'manifest.json');current=parent.inputs();current_digest=digest(current)
    if original!=dict(inputs=current,inputs_sha256=current_digest,stages=parent.stages()):raise ValueError('Original frozen campaign inputs differ')
    state=load(parent.OUT/'scope_reduction_v1/execution_state.json');summary_path=parent.OUT/'scope_reduction_v1/all_results.json';summary=load(summary_path)
    if state!=dict(status='complete_reduced_scope_analysis_evidence_verified',scope='all',audited_trainings=445,target_trainings=445):raise ValueError('Old445 scope not completed; do not overlap campaigns')
    if summary['status']!=state['status'] or summary['audited_trainings']!=445 or len(summary['runs'])!=445:raise ValueError('Original scoped summary incomplete')
    from compact_research_grid import audit_retained_or_live as original_audit
    stage_map={s['name']:s for s in parent.stages()};records=[];hashes={str(summary_path.relative_to(ROOT)):sha(summary_path),str((parent.OUT/'manifest.json').relative_to(ROOT)):sha(parent.OUT/'manifest.json')}
    baselines={}
    for key in design.spec()['models']:
        baselines[key]={}
        for variant in ('zero','fewshot'):
            label=f'baseline_{key}_none_{variant}';stage=stage_map[label];receipt_path=parent.OUT/'receipts'/(label+'.json')
            parent.verify_receipt(stage,load(receipt_path),current_digest);hashes[str(receipt_path.relative_to(ROOT))]=sha(receipt_path)
            value=parent.audit_evaluation(Path(stage['config']),variant,ROOT/parent.baseline_path(key,'none',variant))
            if value!=summary['baselines'][key]['none_'+variant]:raise ValueError('Original BF16 baseline differs from full400 evidence')
            baselines[key]['none_'+variant]=value
        for seed in design.spec()['training_seeds']:
            c=parent.grid.config(key,'none',16,32,seed);label=parent.name(c)
            for suffix in ('train','test','audit','retain'):
                stage=stage_map[label+'_'+suffix];receipt_path=parent.OUT/'receipts'/(stage['name']+'.json')
                parent.verify_receipt(stage,load(receipt_path),current_digest);hashes[str(receipt_path.relative_to(ROOT))]=sha(receipt_path)
            cfg=parent.grid.config_path(c);record=original_audit(cfg)
            matches=[r for r in summary['runs'] if (r['model_key'],r['quantization'],r['rank'],r['alpha'],r['seed'])==(key,'none',16,32,seed)]
            if matches!=[record]:raise ValueError('Original500 summary differs from retained evidence audit')
            records.append(dict(record,train_size=500,reused_from=str(cfg)))
    design.source_rows()
    for c in design.configs():
        if c['max_steps']!=128 or c['learning_rate']!=.0001:raise ValueError('New learning budget differs')
    return dict(status='fifteen_original500_records_and_receipts_reaudited',records=records,baselines=baselines,source_sha256=hashes,old_inputs_sha256=current_digest,shared_dev_test_sha256={s:sha(ROOT/design.spec()['source_data']/(s+'.jsonl')) for s in ('dev','test')})


def inputs():
    files=[design.SPEC,ROOT/'docs/69_sample_size_protocol.md',ROOT/'scripts/cloud/run_sample_size_4090.sh']
    files += [ROOT/'scripts'/s for s in ('research_sample_size.py','run_research_sample_size.py','train_research_samples.py','evaluate_research_samples.py','audit_research_samples.py','compact_research_samples.py')]
    files += list(DATA.rglob('*.json'))+list(DATA.rglob('*.jsonl'))+list((OUT/'configs').glob('*.json'))+[OUT/'reuse500.json']
    if len(list((OUT/'configs').glob('*.json')))!=45:raise ValueError('Exactly45 generated configurations required')
    return dict(original=parent.inputs(),files_sha256={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in sorted(set(files))})


def check():
    design.frozen_parents();counts=design.verify_data()
    _,coefficients=parent.check()  # Full original source/native-token/asset verification, CPU only.
    for c in design.configs():
        if load(ROOT/design.config_path(c))!=c:raise ValueError('New canonical config changed')
    for key in design.spec()['models']:parent.verify_large_probe(key,'none')
    reused=verify_parent_reuse()
    if load(OUT/'reuse500.json')!=reused:raise ValueError('Reuse provenance changed')
    print(json.dumps(dict(status='sample_size_cpu_inputs_and_reuse_verified_not_gpu_execution',new_trainings=45,reused_trainings=15,counts=counts)),flush=True)
    return inputs(),coefficients


def prepare():
    with parent.lock():
        if (OUT/'manifest.json').exists():raise ValueError('Frozen supplement blocks preparation; use run --resume/check')
        design.frozen_parents();design.prepare_data();design.materialize()
        reused=verify_parent_reuse()
        if (OUT/'reuse500.json').exists():
            if load(OUT/'reuse500.json')!=reused:raise ValueError('Prior reuse evidence differs')
        else:fresh(OUT/'reuse500.json',reused)
        current,coefficients=check();disk_guard(coefficients)
        print(json.dumps(dict(status='sample_size_prepared_not_started',new_trainings=45,reused_trainings=15,stages=180)),flush=True)


def disk_guard(coefficients):
    pending=[c for c in design.configs() if not (OUT/'receipts'/(name(c)+'_retain.json')).exists()]
    maximum=max((coefficients[c['model_key']]*16 for c in pending),default=0)
    representative=sum(4*coefficients[c['model_key']]*16 for c in pending if c['seed']==design.spec()['retention']['keep_export_seed'])
    required=len(pending)*64*1024**2+representative+52*maximum+10*1024**3
    free=shutil.disk_usage(OUT).free
    print(json.dumps(dict(disk_free_bytes=free,pending_trainings=len(pending),required_free_bytes=required,estimate_not_guarantee=True)),flush=True)
    if free<required:raise RuntimeError('Insufficient estimated free disk; no old evidence is deleted')


def verify_receipt(stage,receipt,current_digest):
    if receipt['command']!=stage['command'] or receipt['inputs_sha256']!=current_digest or set(receipt['outputs'])!=set(stage['outputs']):raise ValueError('Stage identity/frozen inputs changed')
    for relative,expected in receipt['outputs'].items():
        if (ROOT/relative).exists():
            if sha(ROOT/relative)!=expected:raise ValueError('Completed stage output changed')
        else:verify_deleted_output(Path(stage['config']),relative,expected)


def report(current=None):
    if current is None:current,_=check()
    manifest=load(OUT/'manifest.json');current_digest=digest(current)
    if manifest!=dict(inputs=current,inputs_sha256=current_digest,stages=stages()):raise ValueError('Supplement manifest changed')
    rows=[]
    for stage in stages():verify_receipt(stage,load(OUT/'receipts'/(stage['name']+'.json')),current_digest)
    for c in design.configs():rows.append(dict(audit_retained_or_live(design.config_path(c)),train_size=c['train_size'],reused_from=None))
    reused=verify_parent_reuse();rows+=reused['records']
    if len(rows)!=60 or len({(r['model_key'],r['train_size'],r['seed']) for r in rows})!=60:raise ValueError('Incomplete60 condition coverage')
    cells=[]
    for model in design.spec()['models']:
        for size in design.spec()['sizes']:
            records=[r for r in rows if r['model_key']==model and r['train_size']==size]
            if {r['seed'] for r in records}!=set(design.spec()['training_seeds']):raise ValueError('Incomplete five-seed cell')
            cell=dict(model=model,train_size=size,seeds=sorted(r['seed'] for r in records),macro_f1=parent.summary_statistics([r['quality']['macro_f1'] for r in records]),accuracy=parent.summary_statistics([r['quality']['accuracy'] for r in records]),minimum_class_recall=parent.summary_statistics([r['quality']['minimum_class_recall'] for r in records]),invalid_rate=parent.summary_statistics([r['quality']['invalid_rate'] for r in records]),worker_seconds=parent.summary_statistics([r['cumulative_training_resources']['worker_seconds_all_sessions'] for r in records]),peak_allocated_bytes=parent.summary_statistics([r['cumulative_training_resources']['peak_allocated_bytes_all_sessions'] for r in records]))
            reference={r['seed']:r for r in rows if r['model_key']==model and r['train_size']==500}
            cell['paired_seed_macro_f1_difference_vs_n500']=parent.summary_statistics([r['quality']['macro_f1']-reference[r['seed']]['quality']['macro_f1'] for r in records])
            cell['best_dev_loss']=parent.summary_statistics([r['best_dev_loss'] for r in records])
            cells.append(cell)
    result=dict(status='complete_sample_size60_audited',new_trainings=45,reused_trainings=15,total_conditions=60,cells=cells,runs=rows,baselines=reused['baselines'],protocol_sha256=sha(design.SPEC),evidence_level='Full state audited before checkpoint binary pruning; retained metadata and full400 predictions reaudited;500 records independently reused from original audited campaign.',limitations=design.spec()['limitations'])
    path=OUT/'results.json'
    if path.exists():
        if load(path)!=result:raise ValueError('Existing final results differ; preserve')
    else:fresh(path,result)
    lines=['# BF16 LoRA sample-size results','',result['status'],'',result['limitations'],'','|Model|N|Macro-F1 mean ± sample SD|Accuracy|','|---|---:|---|---:|']
    for c in cells:lines.append(f"|{c['model']}|{c['train_size']}|{c['macro_f1']['mean']:.4f} ± {c['macro_f1']['sample_sd']:.4f}|{c['accuracy']['mean']:.4f}|")
    report_path=OUT/'results.md';text='\n'.join(lines)+'\n'
    if report_path.exists():
        if report_path.read_text(encoding='utf-8')!=text:raise ValueError('Existing readable report differs')
    else:
        with report_path.open('x',encoding='utf-8') as f:f.write(text)
    write_json(OUT/'execution_state.json',dict(stage='complete_sample_size60_audited',new_trainings=45,reused_trainings=15,results_sha256=sha(path)))
    print(json.dumps(dict(status=result['status'],new_trainings=45,reused_trainings=15)),flush=True)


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
            write_json(OUT/'execution_state.json',dict(stage='running',active_stage=stage['name'],attempt=attempt,new_trainings=45,reused_trainings=15))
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
    print('Pause requested. Wait for verified checkpoint/between-stage status AND process exit; full400 generation and cleanup transaction finish first.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['plan','prepare','check','run','report','pause'],nargs='?',default='plan');p.add_argument('--resume',action='store_true');p.add_argument('--finish-cleanup',action='store_true');a=p.parse_args();os.chdir(ROOT)
    if a.action=='plan':print(json.dumps(dict(executable=False,new_trainings=45,reused_trainings=15,total_conditions=60,stages=180,specification=design.spec()),indent=2));return
    if platform.system()!='Linux':raise RuntimeError('Owner Linux4090 only; local tests use isolated fixtures')
    if a.action=='pause':pause()
    elif a.action=='prepare':prepare()
    elif a.action=='run':run(a.resume,a.finish_cleanup)
    else:
        with parent.lock():
            if a.action=='report':report()
            else:check()

if __name__=='__main__':main()
