"""Local CPU completion of the original full LaMP semantic/diagnostic/bootstrap recipe."""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import time
import research_lamp8b as d
from personal_llm_data.personal_data import sha,read_rows
from personal_llm_data.personal_runtime import write_json
ROOT=d.ROOT

def unpack(archive,output):
    archive=Path(archive);expected=archive.with_name(archive.name+'.sha256').read_text(encoding='ascii').split()[0]
    if sha(archive)!=expected:raise ValueError('Downloaded GPU evidence archive hash mismatch')
    with tarfile.open(archive) as t:
        members=t.getmembers();names={m.name for m in members}
        if len(members)!=len(names) or len(members)>2000 or sum(m.size for m in members)>512*2**20 or any(not m.isfile() or Path(m.name).is_absolute() or '..' in Path(m.name).parts or Path(m.name).suffix not in ('.json','.jsonl','.md') or m.size>16*2**20 for m in members):raise ValueError('Unsafe/unexpected GPU export')
        marker='experiments/lamp8b_campaign_v1/gpu_export_manifest.json'
        if marker not in names:raise ValueError('Missing GPU export manifest')
        index=json.loads(t.extractfile(marker).read());expected_paths=set(index['files'])|{marker}
        if names!=expected_paths or index['status']!='complete_gpu_export_cpu_pending':raise ValueError('GPU export manifest inventory differs')
        payload={}
        for m in members:
            b=t.extractfile(m).read()
            if m.name!=marker and (hashlib.sha256(b).hexdigest()!=index['files'][m.name]['sha256'] or len(b)!=index['files'][m.name]['bytes']):raise ValueError('GPU export member changed')
            payload[m.name]=b
    output=Path(output).resolve()
    if not output.is_relative_to((ROOT/'experiments').resolve()):raise ValueError('Private experiment output directory required')
    output.mkdir(parents=True,exist_ok=False)
    for name,b in payload.items():
        p=output/'gpu'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
    return sha(archive)

def verify_gpu(output):
    tree=output/'gpu';base=tree/'experiments/lamp8b_campaign_v1';index=d.load(base/'gpu_export_manifest.json')
    for rel,item in index['files'].items():
        if sha(tree/rel)!=item['sha256']:raise ValueError('Imported GPU artifact changed')
    d.frozen_parents();d.prepare_data();result=d.load(base/'gpu_results.json');state=d.load(base/'execution_state.json')
    if result['status']!='complete_lamp8b_gpu_evidence_cpu_pending' or state['results_sha256']!=sha(base/'gpu_results.json') or len(result['runs'])!=12 or result['protocol_sha256']!=sha(d.SPEC) or sha(tree/'configs/lamp8b_campaign_v1/protocol.json')!=sha(d.SPEC):raise ValueError('Incomplete GPU campaign/protocol')
    test=read_rows(d.DATA/'test.jsonl');predictions=list((base/'baselines').rglob('*.predictions.jsonl'))+list((base/'runs').rglob('*.predictions.jsonl'))
    if len(predictions)!=32:raise ValueError('Expected32 complete generation conditions')
    for p in predictions:
        rows=d.prediction_rows(test,read_rows(p));metrics=d.load(p.with_name(p.name.replace('.predictions.jsonl','.json')))
        if metrics['quality']!=d.quality(rows):raise ValueError('Recomputed full corpus metrics differ')
    from audit_research_grid import scheduled_best
    dev_records=read_rows(d.DATA/'dev.jsonl')
    if {(r['model'],r['precision'],r['seed']) for r in result['runs']}!={(c['model_key'],c['quantization'],c['seed']) for c in d.configs()}:raise ValueError('GPU12 condition coverage differs')
    for record in result['runs']:
        c=d.canonical_config(record['model'],record['precision'],record['seed']);run=tree/c['output_dir'];summary=d.load(run/'training_summary.json');inputs=d.load(run/'run_inputs.json');state_cp=d.load(run/'checkpoints/checkpoint-128/trainer_state.json');best=scheduled_best(state_cp['log_history'])
        if record!=d.load(run/'audit.json') or summary['inputs']!=inputs or summary['counts']!=dict(train=500,dev=1500,test=1496) or summary['completed_optimizer_steps']!=128 or state_cp['global_step']!=128 or summary['best_step']!=best['step'] or summary['best_dev_loss']!=best['eval_loss'] or record['adapter_sha256']!=summary['adapter_sha256']:raise ValueError('Imported training/selection metadata inconsistent')
        events=read_rows(run/'progress.jsonl')
        if len([e for e in events if 'loss' in e.get('logs',{})])!=128 or [(e['step'],e['logs']['eval_loss']) for e in events if 'eval_loss' in e.get('logs',{})]!=[(e['step'],e['eval_loss']) for e in state_cp['log_history'] if 'eval_loss' in e]:raise ValueError('Imported full128/eight-dev curve differs')
        for step in {128,best['step']}:
            cp=run/'checkpoints'/f'checkpoint-{step}';receipt=d.load(cp/'personal_checkpoint_receipt.json')
            if receipt['inputs']!=inputs or receipt['checkpoint']['step']!=step:raise ValueError('Checkpoint receipt/input identity differs')
            for name in ('adapter_config.json','trainer_state.json'):
                if sha(cp/name)!=receipt['checkpoint']['files_sha256'][name]:raise ValueError('Checkpoint metadata hash differs')
            if step==best['step'] and receipt['checkpoint']['files_sha256']['adapter_model.safetensors']!=summary['adapter_sha256']:raise ValueError('Selected adapter hash declaration differs')
        sessions=d.load(run/'training_sessions.json')
        for rel,h in sessions['files_sha256'].items():
            if sha(tree/rel)!=h:raise ValueError('Imported cumulative session evidence changed')
        dev=d.load(run/'evaluation/full_dev.json');items=read_rows(run/'evaluation/full_dev.per_item.jsonl')
        if len(items)!=1500 or [str(r['id']) for r in items]!=[str(r['id']) for r in dev_records] or any(not math.isfinite(r['loss']) or r['supervised_tokens']<=0 for r in items):raise ValueError('Full native selected dev evidence missing')
        tokens=sum(r['supervised_tokens'] for r in items)
        if dev['supervised_tokens']!=tokens or dev['token_weighted_nll']!=sum(r['loss']*r['supervised_tokens'] for r in items)/tokens:raise ValueError('Selected native dev NLL differs')
    manifest=d.load(base/'manifest.json')
    import run_lamp8b_campaign as controller
    expected_stages=controller.stages()
    def normalized(value):
        if isinstance(value,str):return value.replace('\\','/')
        if isinstance(value,list):return [normalized(v) for v in value]
        if isinstance(value,dict):return {k:normalized(v) for k,v in value.items()}
        return value
    if len(manifest['stages'])!=68:raise ValueError('GPU stage coverage differs')
    for expected,actual in zip(expected_stages,manifest['stages']):
        expected=normalized(expected);expected['command'][0]=actual['command'][0]
        if expected!=actual:raise ValueError('Canonical GPU command/stage changed')
    for rel,h in manifest['inputs']['files_sha256'].items():
        p=ROOT/rel
        if p.exists() and sha(p)!=h:raise ValueError('Local scientific input differs from GPU freeze: '+rel)
    if len(list((base/'receipts').glob('*.json')))!=68:raise ValueError('Expected68 GPU stage receipts')
    for stage in manifest['stages']:
        rec=d.load(base/'receipts'/(stage['name']+'.json'))
        if rec['command']!=stage['command'] or rec['inputs_sha256']!=__import__('run_research_analysis').digest(manifest['inputs']):raise ValueError('GPU stage provenance differs')
        for rel,h in rec['outputs'].items():
            p=tree/rel
            if p.exists() and sha(p)!=h:raise ValueError('GPU receipt output changed')
    return result

def roberta_assets():
    from huggingface_hub import snapshot_download
    directory=Path(snapshot_download('roberta-large',local_files_only=True));files=[p for p in directory.iterdir() if p.is_file()]
    if not (directory/'config.json').exists() or not any(p.name in ('model.safetensors','pytorch_model.bin') for p in files):raise ValueError('Complete cached roberta-large weights required; no automatic download')
    package=Path(importlib.util.find_spec('bert_score').origin).parent;table=package/'rescale_baseline/en/roberta-large.tsv'
    if not table.exists():raise ValueError('Original BERTScore rescale table missing')
    return dict(snapshot_directory=str(directory),files_sha256={p.name:sha(p) for p in sorted(files)},rescale_table_sha256=sha(table),bert_score_implementation_sha256={p.name:sha(p) for p in (package/'utils.py',package/'scorer.py')})

def bindings(output,archive_sha):
    files=[ROOT/'scripts/analyze_lamp8b_campaign.py',ROOT/'scripts/research_lamp8b.py',d.SPEC]+[ROOT/name for name in d.spec()['frozen_parent_sha256']]+[d.DATA/'test.jsonl',d.DATA/'manifest.json']
    return dict(archive_sha256=archive_sha,python=platform.python_version(),packages={p:importlib.metadata.version(p) for p in ('torch','transformers','bert-score','numpy','sacrebleu','rouge-score')},files_sha256={str(p.relative_to(ROOT)):sha(p) for p in files},roberta_large=roberta_assets())

def paths_for(output,c):
    base=output/'gpu/experiments/lamp8b_campaign_v1';run=output/'gpu'/c['output_dir'];prefix=base/'baselines'/(c['model_key']+'_'+c['quantization'])
    return dict(base_no_profile=prefix/'no_profile.predictions.jsonl',base_profile=prefix/'profile.predictions.jsonl',adapter_no_profile=run/'evaluation/no_profile.predictions.jsonl',adapter_profile=run/'evaluation/profile.predictions.jsonl')

def jobs(output):
    result=[]
    for c in d.configs():
        label=d.condition_name(c);paths=paths_for(output,c);shared=[v for key,p in paths.items() for v in ('--'+key.replace('_','-'),str(p))]
        result += [dict(name=label+'_bertscore',kind='bertscore',script='scripts/bertscore_eval.py',args=shared+['--model','roberta-large','--batch-size','32','--bootstrap','2000','--seed','20251206']),dict(name=label+'_errors',kind='errors',script='scripts/analyze_predictions.py',args=shared+['--data',str(d.DATA/'test.jsonl')]),dict(name=label+'_copy',kind='copy',config=c),dict(name=label+'_bootstrap',kind='bootstrap',script='scripts/paired_bootstrap.py',args=shared+['--samples','2000','--seed','20251206'])]
        if c['quantization']=='nf4':
            bf=d.canonical_config(c['model_key'],'none',c['seed']);result.append(dict(name=label+'_vs_bf16',kind='direct',script='scripts/paired_adapter_comparison.py',args=['--reference-system',str(paths_for(output,bf)['adapter_profile']),'--candidate-system',str(paths['adapter_profile']),'--reference-name','bf16_r16_a32','--candidate-name','nf4_r16_a32','--samples','2000','--seed','20251206']))
    if len(result)!=54:raise ValueError('Expected54 CPU jobs')
    return result

def copy_diagnostics(output,c):
    source={str(r['id']):r for r in read_rows(d.DATA/'test.jsonl')};conditions={}
    for name,p in paths_for(output,c).items():
        groups={'all':[],'reference_in_history':[],'reference_not_in_history':[]}
        for r in read_rows(p):
            history=[h['text'] for h in source[str(r['id'])]['profile']];copied=r['prediction'] in history;groups['all'].append(copied);groups['reference_in_history' if r['reference'] in history else 'reference_not_in_history'].append(copied)
        if [len(groups[k]) for k in ('all','reference_in_history','reference_not_in_history')]!=[1496,43,1453]:raise ValueError('Complete original43/1453 strata required')
        conditions[name]={g:dict(samples=len(v),exact_history_count=sum(v),exact_history_rate=sum(v)/len(v)) for g,v in groups.items()}
    return dict(scope='descriptive exact-copy diagnostic; not proof of deep style or factual error',conditions=conditions)

def validate_job(job,value):
    if job['kind']=='copy':
        if set(value['conditions'])!={'base_no_profile','base_profile','adapter_no_profile','adapter_profile'}:raise ValueError('Copy condition coverage differs')
        return
    if value.get('samples')!=1496:raise ValueError('Full1496 CPU evaluation required')
    if job['kind']=='bertscore' and (not value['idf'] or not value['rescale_with_baseline'] or value['model']!='roberta-large'):raise ValueError('Original BERTScore recipe differs')
    if job['kind'] in ('bootstrap','direct') and (value['bootstrap_resamples']!=2000 or value['seed']!=20251206):raise ValueError('Original corpus bootstrap budget differs')

def finish(output,inputs,gpu):
    completed={}
    for job in jobs(output):
        receipt=d.load(output/'receipts'/(job['name']+'.json'));p=output/receipt['result']
        if receipt['inputs']!=inputs or receipt['job']!=job or not p.resolve().is_relative_to(output.resolve()) or receipt['result_sha256']!=sha(p):raise ValueError('CPU completed output changed')
        value=d.load(p);validate_job(job,value);completed[job['name']]=value
    semantic=[]
    for model in d.spec()['models']:
        for mode in d.spec()['quantizations']:
            rows=[completed[d.condition_name(d.canonical_config(model,mode,seed))+'_bertscore'] for seed in d.spec()['training_seeds']]
            semantic.append(dict(model=model,precision=mode,conditions={key:{metric:d.summary([r['condition_scores'][key][metric] for r in rows]) for metric in ('precision','recall','f1')} for key in rows[0]['condition_scores']}))
    report=dict(status='complete_lamp8b12_full_evaluation_audited',gpu=gpu,semantic_three_seed_cells=semantic,cpu_jobs=54,original_corpus_bootstraps=18,original_bertscore_jobs=12,all_cpu_results=completed,inputs=inputs,limits=d.spec()['limits'])
    d.fresh(output/'final_results.json',report);write_json(output/'execution_state.json',dict(stage=report['status'],cpu_jobs=54,result_sha256=sha(output/'final_results.json')));print(json.dumps(dict(status=report['status'],output=str(output))))

def run(archive,output,resume=False,retry_failed=False):
    output=Path(output).resolve()
    if resume:
        state=d.load(output/'execution_state.json');prior=d.load(output/'local_manifest.json')
        if state['stage']!='paused_between_cpu_jobs' and not (retry_failed and state['stage']=='failed_preserved'):raise ValueError('Only verified pause or explicit diagnosed --retry-failed may resume')
        archive_sha=sha(archive)
        if archive_sha!=prior['inputs']['archive_sha256']:raise ValueError('Input GPU archive changed')
    else:
        if retry_failed:raise ValueError('Explicit retry also requires --resume')
        archive_sha=unpack(archive,output)
    gpu=verify_gpu(output);current=bindings(output,archive_sha)
    if resume:
        if current!=prior['inputs'] or prior['jobs']!=jobs(output):raise ValueError('Frozen local evaluation inputs/jobs changed')
    else:d.fresh(output/'local_manifest.json',dict(inputs=current,jobs=jobs(output)))
    pause=output/'pause.request'
    if resume and pause.exists():pause.rename(output/f'pause.consumed.{time.time_ns()}')
    for job in jobs(output):
        receipt=output/'receipts'/(job['name']+'.json')
        if receipt.exists():
            saved=d.load(receipt)
            if saved['inputs']!=current or saved['job']!=job or not (output/saved['result']).resolve().is_relative_to(output.resolve()) or sha(output/saved['result'])!=saved['result_sha256']:raise ValueError('Completed CPU receipt differs')
            continue
        if pause.exists():write_json(output/'execution_state.json',dict(stage='paused_between_cpu_jobs',next_job=job['name']));return
        attempts=output/'attempts'/job['name']
        if attempts.exists() and not (resume and retry_failed and state.get('active_job')==job['name']):raise ValueError('Incomplete CPU attempt preserved; diagnose before explicit retry')
        attempts.mkdir(parents=True,exist_ok=True);attempt=attempts/str(len(list(attempts.iterdir()))+1);attempt.mkdir();target=attempt/'result.json';write_json(output/'execution_state.json',dict(stage='running_cpu_evaluation',active_job=job['name'],attempt=str(attempt.relative_to(output))))
        try:
            if job['kind']=='copy':d.fresh(target,copy_diagnostics(output,job['config']))
            else:
                command=[sys.executable,'-u',str(ROOT/job['script']),*job['args'],'--output',str(target)];d.fresh(attempt/'command.json',command)
                with (attempt/'stdout.log').open('x',encoding='utf-8') as out,(attempt/'stderr.log').open('x',encoding='utf-8') as err:subprocess.run(command,cwd=ROOT,stdout=out,stderr=err,check=True)
            validate_job(job,d.load(target))
            if bindings(output,archive_sha)!=current:raise ValueError('Local CPU scientific inputs/model cache changed during job')
            d.fresh(receipt,dict(inputs=current,result=target.relative_to(output).as_posix(),result_sha256=sha(target),job=job))
        except BaseException as error:
            d.fresh(attempt/'failure.json',dict(error_type=type(error).__name__,message=str(error)));write_json(output/'execution_state.json',dict(stage='failed_preserved',active_job=job['name'],attempt=str(attempt.relative_to(output))));raise
    finish(output,current,gpu)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['plan','run','pause'],nargs='?',default='plan');p.add_argument('--input',type=Path);p.add_argument('--output',type=Path);p.add_argument('--resume',action='store_true');p.add_argument('--retry-failed',action='store_true');a=p.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1',PYTHONIOENCODING='utf-8')
    if a.action=='plan':print(json.dumps(dict(executable=False,cpu_only=True,cpu_jobs=54,bertscore=12,error_analysis=12,copy_diagnostics=12,original_2x2_bootstraps=12,original_nf4_vs_bf16_bootstraps=6,full_test=1496,roberta_required='existing offline roberta-large cache')));return
    if not a.output:p.error('--output required')
    if a.action=='pause':
        if not (a.output/'local_manifest.json').exists():raise ValueError('No active local evaluation')
        d.fresh(a.output/'pause.request',dict(time=time.time()));print('Pause requested: original statistical job finishes first; do not close computer until paused state and process exit.');return
    if not a.input:p.error('--input required')
    run(a.input,a.output,a.resume,a.retry_failed)

if __name__=='__main__':main()
