"""Finite12 data-resampling runs; copied stage executor from frozen sample-size controller."""
import argparse
import json
import math
import statistics
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import research_data_resampling as design
import run_research_analysis as parent
from personal_llm_data.personal_data import sha
from personal_llm_data.personal_runtime import write_json
from train_research_resampling import inputs_snapshot,verify_checkpoint
from compact_research_resampling import audit_retained_or_live,verify_deleted_output
ROOT=design.ROOT
OUT=ROOT/'experiments/research_data_resampling_v1'
DATA=ROOT/'data/processed/research_data_resampling_v1'
fresh=design.fresh
load=design.load
name=design.condition_name
digest=parent.digest

def inputs():
    files=[design.SPEC,ROOT/'docs/74_data_resampling_protocol.md',ROOT/'scripts/cloud/run_data_resampling_4090.sh',OUT/'prerequisites.json']
    files += [ROOT/'scripts'/s for s in ('research_data_resampling.py','run_research_data_resampling.py','train_research_resampling.py','evaluate_research_resampling.py','audit_research_resampling.py','compact_research_resampling.py')]
    files += list(DATA.rglob('*.json'))+list(DATA.rglob('*.jsonl'))+list((OUT/'configs').glob('*.json'))
    if len(list((OUT/'configs').glob('*.json')))!=12:raise ValueError('Exactly12 canonical configs required')
    return dict(original=parent.inputs(),files_sha256={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in sorted(set(files))})

def prerequisite():
    import run_research_followup as followup
    path=followup.OUT/'execution_state.json';state=load(path)
    if state['stage']!='complete_six_fewshot_and_statistics_export_verified':raise ValueError('Complete follow-up six generations/export first')
    archive=followup.OUT/'dayan-followup-statistics.tar.gz'
    if sha(archive)!=state['archive_sha256']:raise ValueError('Follow-up archive changed')
    return dict(prior=followup.prior_inputs(),phaseA_state_sha256=sha(path),phaseA_archive_sha256=sha(archive))

def check():
    design.frozen_parents();counts=design.verify_data()
    if load(OUT/'prerequisites.json')!=prerequisite():raise ValueError('Original completed campaign evidence changed')
    from transformers import AutoTokenizer
    from personal_llm_data.research_sft import encode_row
    cfg=next(design.configs());tokenizer=AutoTokenizer.from_pretrained(str(ROOT/cfg['model_name_or_path']),local_files_only=True,trust_remote_code=False)
    for split,rows in design.source_rows().items():
        for row in rows:encode_row(tokenizer,row,'qwen3_8b',1536,64)
    for c in design.configs():
        if load(ROOT/design.config_path(c))!=c:raise ValueError('Canonical config changed')
    parent.verify_large_probe('qwen3_8b','none')
    coefficient,_=parent.grid.projection_coefficient(ROOT/cfg['model_name_or_path'],cfg['target_modules'])
    print(json.dumps(dict(status='resampling_cpu_inputs_verified_not_training',new_trainings=12,counts=counts)),flush=True)
    return inputs(),{'qwen3_8b':coefficient}

def prepare():
    with parent.lock():
        if (OUT/'manifest.json').exists():raise ValueError('Frozen resampling blocks prepare; use check/resume')
        design.frozen_parents();design.prepare_data();design.materialize();prior=prerequisite()
        if (OUT/'prerequisites.json').exists():
            if load(OUT/'prerequisites.json')!=prior:raise ValueError('Prepared prior evidence changed')
        else:fresh(OUT/'prerequisites.json',prior)
        _,coefficients=check();disk_guard(coefficients)
        print(json.dumps(dict(status='data_resampling12_prepared_not_started',new_trainings=12,stages=48)),flush=True)

def summary_statistics(values):
    if len(values) not in (2,3) or any(not math.isfinite(v) for v in values):raise ValueError('Exactly two optimization seeds or three draw means required')
    return dict(mean=statistics.mean(values),sample_sd=statistics.stdev(values),minimum=min(values),maximum=max(values),n=len(values))

def report(current):
    frozen=digest(current)
    for s in stages():verify_receipt(s,load(OUT/'receipts'/(s['name']+'.json')),frozen)
    rows=[dict(audit_retained_or_live(design.config_path(c)),train_size=c['train_size']) for c in design.configs()]
    if len(rows)!=12 or len({(r['data_selection_seed'],r['train_size'],r['seed']) for r in rows})!=12:raise ValueError('Incomplete12 condition coverage')
    cells=[]
    for data_seed in design.spec()['data_selection_seeds']:
        for n in design.spec()['sizes']:
            values=[r for r in rows if r['data_selection_seed']==data_seed and r['train_size']==n]
            if {r['seed'] for r in values}!=set(design.spec()['training_seeds']):raise ValueError('Both optimization seeds required')
            cells.append(dict(data_selection_seed=data_seed,train_size=n,optimization_seeds=sorted(r['seed'] for r in values),macro_f1=summary_statistics([r['quality']['macro_f1'] for r in values]),accuracy=summary_statistics([r['quality']['accuracy'] for r in values]),minimum_class_recall=summary_statistics([r['quality']['minimum_class_recall'] for r in values]),invalid_rate=summary_statistics([r['quality']['invalid_rate'] for r in values]),worker_seconds=summary_statistics([r['cumulative_training_resources']['worker_seconds_all_sessions'] for r in values]),peak_allocated_bytes=summary_statistics([r['cumulative_training_resources']['peak_allocated_bytes_all_sessions'] for r in values])))
    across=[dict(train_size=n,data_draws=3,optimization_seeds_each=2,macro_f1_draw_means=summary_statistics([c['macro_f1']['mean'] for c in cells if c['train_size']==n])) for n in design.spec()['sizes']]
    result=dict(status='complete_data_resampling12_audited',new_trainings=12,runs=rows,cells=cells,across_three_data_draws=across,protocol_sha256=sha(design.SPEC),limitations=design.spec()['limitations'])
    path=OUT/'results.json'
    if path.exists():
        if load(path)!=result:raise ValueError('Preserve changed final results')
    else:fresh(path,result)
    text='# Qwen BF16 real-data resampling\n\n'+result['limitations']+'\n\n|Data seed|N|Macro-F1 mean / optimization-seed sample SD|\n|---|---:|---:|\n'+'\n'.join(f"|{c['data_selection_seed']}|{c['train_size']}|{c['macro_f1']['mean']:.5f} / {c['macro_f1']['sample_sd']:.5f}|" for c in cells)+'\n'
    report_path=OUT/'results.md'
    if report_path.exists():
        if report_path.read_text(encoding='utf-8')!=text:raise ValueError('Readable report changed')
    else:report_path.write_text(text,encoding='utf-8')
    write_json(OUT/'execution_state.json',dict(stage=result['status'],new_trainings=12,results_sha256=sha(path)))
    print(json.dumps(dict(status=result['status'],new_trainings=12)),flush=True)

def package():
    with parent.lock():
        current,_=check();report(current);archive=OUT/'dayan-data-resampling-analysis.tar.gz';paths=[OUT/'results.json',OUT/'results.md',OUT/'manifest.json',OUT/'prerequisites.json',design.SPEC]+sorted((OUT/'receipts').glob('*.json'))
        paths += [ROOT/c['output_dir']/rel for c in design.configs() for rel in ('audit.json','training_summary.json','progress.jsonl','run_config.json','run_inputs.json','training_sessions.json','retention/plan.json','retention/complete.json')]
        if archive.exists():raise FileExistsError('Preserve existing analysis package')
        with tarfile.open(archive,'w:gz') as t:
            for p in paths:t.add(p,arcname=p.relative_to(ROOT).as_posix())
        (OUT/(archive.name+'.sha256')).write_text(sha(archive)+'  '+archive.name+'\n',encoding='ascii');print(json.dumps(dict(archive=str(archive),sha256=sha(archive))))

def stages():
    result=[]
    for c in design.configs():
        cfg=design.config_path(c);run=Path(c['output_dir']);evaluation=run/'evaluation/adapter.json';label=name(c)
        def add(suffix,command,outputs):result.append(dict(name=label+'_'+suffix,kind=suffix,config=str(cfg),command=[sys.executable,'-u',*map(str,command)],outputs=list(map(str,outputs))))
        add('train',['scripts/train_research_resampling.py','--config',cfg,'--execute'],[run/'training_summary.json',run/'training_sessions.json',run/'progress.jsonl',run/'run_inputs.json',run/'adapter/adapter_model.safetensors',run/'checkpoints/checkpoint-128/personal_checkpoint_receipt.json'])
        add('test',['scripts/evaluate_research_resampling.py','--config',cfg,'--condition','adapter','--output',evaluation,'--execute'],[evaluation,evaluation.with_suffix('.predictions.jsonl'),evaluation.with_suffix('.receipt.json')])
        add('audit',['scripts/audit_research_resampling.py','--config',cfg,'--output',run/'audit.json'],[run/'audit.json'])
        add('retain',['scripts/compact_research_resampling.py','--config',cfg,'--execute'],[run/'retention/plan.json',run/'retention/complete.json'])
    return result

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
    print('Pause requested. Wait for verified checkpoint/between-stage status AND process exit; full400 generation and cleanup transaction finish first.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['plan','prepare','check','run','report','pause','package'],nargs='?',default='plan');p.add_argument('--resume',action='store_true');p.add_argument('--finish-cleanup',action='store_true');a=p.parse_args();os.chdir(ROOT)
    if a.action=='plan':print(json.dumps(dict(executable=False,new_trainings=12,stages=48,specification=design.spec()),indent=2));return
    if platform.system()!='Linux':raise RuntimeError('Owner Linux4090 only; local tests use CPU fixtures')
    if a.action=='pause':pause()
    elif a.action=='prepare':prepare()
    elif a.action=='run':run(a.resume,a.finish_cleanup)
    elif a.action=='package':package()
    else:
        with parent.lock():
            current,_=check()
            if a.action=='report':report(current)

if __name__=='__main__':main()
