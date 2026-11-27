"""Operational subset dispatcher; original scientific commands/manifest stay immutable."""
import argparse
import json
from pathlib import Path
import platform
import os
import subprocess
import sys
import time
import run_research_analysis as base
from run_research_analysis import ROOT,OUT,RUNS,PROBES,grid,name,lock,check,digest,stages,verify_large_probe,disk_guard,load,fresh,verify_receipt,verify_checkpoint,inputs_snapshot,sha,write_json,inputs
SPEC=ROOT/'configs/research_banking_v2/cross_backbone_subset.json'
SCOPE_DIR=OUT/'scope_reduction_v1'

def subset_conditions(scope='all'):
    spec=load(SPEC)
    if scope not in ('all','qwen','comparators'):raise ValueError('Unknown reduced scope')
    anchors={(row['mode'],row['rank'],row['alpha']) for row in spec['anchors']}
    result=[]
    for condition in grid.configs():
        if condition['seed'] not in spec['training_seeds']:continue
        key=condition['model_key']
        primary=key==spec['qwen_model'] and scope in ('all','qwen')
        comparison=key in spec['comparison_models'] and scope in ('all','comparators') and (condition['quantization'],condition['lora_r'],condition['lora_alpha']) in anchors
        if primary or comparison:result.append(condition)
    expected={'all':445,'qwen':375,'comparators':70}[scope]
    if len(result)!=expected:raise ValueError('Reduced scope coverage differs from declared budget')
    return result

def subset_stages(scope='all'):
    conditions=subset_conditions(scope);identities={base.name(condition) for condition in conditions};allowed={identity+'_'+suffix for identity in identities for suffix in ('train','test','audit','retain')};keys={condition['model_key'] for condition in conditions};result=[]
    for stage in stages():
        if stage['kind']=='cpu':result.append(stage);continue
        if stage['kind']=='baseline':
            if any(stage['name'].startswith('baseline_'+key+'_') for key in keys):result.append(stage)
        elif stage['name'] in allowed:result.append(stage)
    return result

def freeze_scope(current_digest):
    expected=dict(original_inputs_sha256=current_digest,scope_spec_sha256=sha(SPEC),dispatcher_sha256=sha(Path(__file__)),conditions=[base.name(condition) for condition in subset_conditions()],original_full_manifest_retained=True,scope_reduction_authorized_by_owner=True)
    path=SCOPE_DIR/'manifest.json'
    if path.exists():
        if load(path)!=expected:raise ValueError('Frozen operational subset changed')
    else:fresh(path,expected)

def subset_report(current,selected,scope):
    # Full retained-evidence audits and original receipt checks; original global status remains partial.
    base.report(current,selected)
    snapshot=load(OUT/'progress_summary.json');wanted={base.name(condition) for condition in subset_conditions(scope)}
    rows=[row for row in snapshot['runs'] if grid.identity(row['model_key'],row['quantization'],row['rank'],row['alpha'],row['seed']) in wanted]
    if len(rows)!=len(wanted):raise ValueError('Reduced-scope audits incomplete')
    result=dict(status='complete_reduced_scope_analysis_evidence_verified',scope=scope,audited_trainings=len(rows),target_trainings=len(wanted),runs=rows,baselines={key:value for key,value in snapshot['baselines'].items() if key in {row['model_key'] for row in rows}},cells=base.aggregate(rows,snapshot['baselines']),evidence_level=snapshot['evidence_level'],limitations='Qwen full response surface; two comparator models validate seven predetermined anchors only; no universal rank/alpha optimum or full1125 completion claim. Original maintenance cost caveat remains applicable.')
    path=SCOPE_DIR/(scope+'_results.json')
    if path.exists():
        if load(path)!=result:raise ValueError('Existing reduced summary changed')
    else:fresh(path,result)
    write_json(SCOPE_DIR/'execution_state.json',dict(status=result['status'],scope=scope,audited_trainings=len(rows),target_trainings=len(wanted)))
    print(json.dumps(dict(status=result['status'],scope=scope,audited_trainings=len(rows),target_trainings=len(wanted))),flush=True)

def run(scope="all",resume=False,checkpoint=None,finish_cleanup=False):
    with lock():
        if (RUNS/'manifest.json').exists():raise ValueError('Old full-retention campaign exists; preserve it. This entry does not silently migrate or prune old runs.')
        current,coefficients=check();current_digest=digest(current);selected=subset_stages(scope);conditions=subset_conditions(scope)
        for key,precision in dict.fromkeys((condition['model_key'],condition['quantization']) for condition in conditions):verify_large_probe(key,precision)
        disk_guard(conditions,coefficients)
        expected=dict(inputs=current,inputs_sha256=current_digest,stages=stages());manifest=OUT/'manifest.json';previous=load(OUT/'execution_state.json') if (OUT/'execution_state.json').exists() else {}
        if manifest.exists():
            if not resume or load(manifest)!=expected:raise ValueError('Existing global grid requires --resume and identical frozen inputs')
        else:
            if resume:raise ValueError('No grid manifest to resume')
            if any((ROOT/path).exists() for stage in stages() for path in stage['outputs']):raise FileExistsError('Prior unreceipted output retained')
            fresh(manifest,expected)
        freeze_scope(current_digest)
        if resume and checkpoint is None and previous.get('stage')=='paused_checkpoint_verified':
            checkpoint=previous['checkpoint']
        if finish_cleanup:
            recovery=[stage for stage in selected if stage['kind']=='retain' and stage['name']==previous.get('active_stage')]
            if previous.get('stage')!='failed' or len(recovery)!=1:raise ValueError('Explicit cleanup completion requires exactly the previously failed retention stage')
            selected=recovery+[stage for stage in selected if stage!=recovery[0]]
        subprocess.run([sys.executable,'scripts/prepare_8b_4090.py','check'],check=True)
        if resume and (OUT/'pause.request').exists():(OUT/'pause.request').rename(OUT/f'pause.consumed.{time.time_ns()}')
        for stage in selected:
            path=OUT/'receipts'/(stage['name']+'.json')
            if path.exists():verify_receipt(stage,load(path),current_digest);continue
            if (OUT/'pause.request').exists():write_json(OUT/'execution_state.json',dict(stage='paused_between_stages',next_stage=stage['name']));return
            attempts=OUT/'attempts'/stage['name'];command=list(stage['command'])
            if stage['kind']=='train':
                condition=load(ROOT/stage['config']);origin=OUT/'origins'/(name(condition)+'.json');expected_origin=dict(config_sha256=sha(ROOT/stage['config']),run_path=condition['output_dir'],inputs_sha256=current_digest)
                if not origin.exists():
                    target=ROOT/condition['output_dir']
                    if target.exists() and any(target.iterdir()):raise ValueError('Unowned existing run; preserve it without automatic adoption')
                    fresh(origin,expected_origin)
                elif load(origin)!=expected_origin:raise ValueError('Run ownership/input mismatch')
            if attempts.exists():
                if stage['kind']=='retain' and finish_cleanup and previous.get('stage')=='failed' and previous.get('active_stage')==stage['name']:
                    command+=['--finish-cleanup']
                elif stage['kind']!='train' or not checkpoint or previous.get('stage')!='paused_checkpoint_verified' or previous.get('active_stage')!=stage['name']:raise ValueError('Prior incomplete/failed attempt retained; no automatic retry')
                if stage['kind']=='train':
                    condition=load(ROOT/stage['config']);target=Path(checkpoint).resolve()
                    if target.parent!=(ROOT/condition['output_dir']/'checkpoints').resolve() or target!=Path(previous['checkpoint']).resolve():raise ValueError('Wrong paused checkpoint')
                    verify_checkpoint(target,inputs_snapshot(condition,Path(stage['config'])));command+=['--resume-from-checkpoint',str(target)]
            elif any((ROOT/relative).exists() for relative in stage['outputs']):raise FileExistsError('Unreceipted partial evidence retained')
            if stage['kind']=='train':
                condition=load(ROOT/stage['config']);disk_guard([condition],coefficients)
            attempts.mkdir(parents=True,exist_ok=True);attempt=len(list(attempts.glob('*.started.json')))+1
            started=time.monotonic();fresh(attempts/f'{attempt}.started.json',dict(command=command,started_unix=time.time()))
            write_json(OUT/'execution_state.json',dict(stage='running',active_stage=stage['name'],attempt=attempt,selected_trainings=len(conditions)))
            print(json.dumps(dict(stage='running',active_stage=stage['name'],attempt=attempt)),flush=True)
            try:
                with (attempts/f'{attempt}.stdout.log').open('xb') as out,(attempts/f'{attempt}.stderr.log').open('xb') as err:subprocess.run(command,check=True,stdout=out,stderr=err)
                worker_seconds=time.monotonic()-started
                if digest(inputs())!=current_digest:raise ValueError('Frozen scientific inputs/code changed')
                if stage['kind']=='train':
                    condition=load(ROOT/stage['config']);status=load(ROOT/condition['output_dir']/'run_status.json')
                    if status['stage']=='paused_checkpoint_verified':
                        verify_checkpoint(Path(status['checkpoint']),inputs_snapshot(condition,Path(stage['config'])))
                        step=status['evidence']['step'];metrics=load(ROOT/condition['output_dir']/f'pause_metrics.{step}.json')
                        fresh(attempts/f'{attempt}.finished.json',dict(status='paused',worker_seconds=worker_seconds,metrics=metrics,inputs_sha256=current_digest))
                        write_json(OUT/'execution_state.json',dict(stage='paused_checkpoint_verified',active_stage=stage['name'],checkpoint=status['checkpoint']));return
                    metrics=load(ROOT/condition['output_dir']/'training_summary.json')
                    fresh(attempts/f'{attempt}.finished.json',dict(status='completed',worker_seconds=worker_seconds,metrics={key:metrics[key] for key in ('elapsed_seconds_this_session','peak_allocated_bytes','peak_reserved_bytes')},inputs_sha256=current_digest))
                    session_paths=sorted(attempts.glob('*.finished.json'),key=lambda path:int(path.name.split('.')[0]))
                    if len(session_paths)!=len(list(attempts.glob('*.started.json'))):raise ValueError('Some training attempts lack end-of-session evidence')
                    sessions=[load(path) for path in session_paths]
                    if any(item['inputs_sha256']!=current_digest or item['status'] not in ('paused','completed') for item in sessions):raise ValueError('Invalid session history')
                    fresh(ROOT/condition['output_dir']/'training_sessions.json',dict(files_sha256={str(path.relative_to(ROOT)):sha(path) for path in session_paths},sessions=sessions))
                prerequisite=None
                if stage['config']:
                    condition=load(ROOT/stage['config']);prerequisite=sha(PROBES/(condition['model_key']+'_'+condition['quantization'])/'complete.json')
                fresh(path,dict(command=stage['command'],executed_command=command,inputs_sha256=current_digest,rank64_probe_sha256=prerequisite,elapsed_seconds_this_attempt=time.monotonic()-started,outputs={relative:sha(ROOT/relative) for relative in stage['outputs']}))
            except BaseException:
                failed_end=attempts/f'{attempt}.failed.json'
                if not failed_end.exists():fresh(failed_end,dict(status='failed_preserved',elapsed_seconds_this_attempt=time.monotonic()-started))
                write_json(OUT/'execution_state.json',dict(stage='failed',active_stage=stage['name'],attempt=attempt));raise
        subset_report(current,selected,scope)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['plan','run','report'],default='plan',nargs='?');parser.add_argument('--scope',choices=['all','qwen','comparators'],default='all');parser.add_argument('--resume',action='store_true');parser.add_argument('--checkpoint');parser.add_argument('--finish-cleanup',action='store_true');args=parser.parse_args();os.chdir(ROOT)
    if args.action=='plan':print(json.dumps(dict(executable=False,scope=args.scope,trainings=len(subset_conditions(args.scope)),stages=len(subset_stages(args.scope)),specification=load(SPEC)),indent=2));return
    if platform.system()!='Linux':raise RuntimeError('Owner cloud only')
    if args.action=='run':
        if not args.resume:parser.error('Existing campaign continuation requires explicit --resume')
        run(args.scope,args.resume,args.checkpoint,args.finish_cleanup)
    else:
        with lock():
            current,_=check();freeze_scope(digest(current));subset_report(current,subset_stages(args.scope),args.scope)

if __name__=='__main__':main()
