"""Read-only full-state, full1496 generation and full1500 selected-dev LaMP audit."""
import json
import math
from pathlib import Path
from personal_llm_data.personal_data import sha,read_rows
from audit_research_grid import scheduled_best
from train_lamp8b import inputs_snapshot,verify_checkpoint,validate_config,ROOT
import research_lamp8b as d

def audit_evaluation(config_path,action,profile,output,inputs=None):
    c=d.load(config_path);validate_config(c);inputs=inputs or inputs_snapshot(c,config_path);receipt=d.load(output.with_suffix('.receipt.json'));value=d.load(output);source=ROOT/c['data_dir']/('dev.jsonl' if action=='dev' else 'test.jsonl');rows=output.with_suffix('.per_item.jsonl' if action=='dev' else '.predictions.jsonl');condition='selected_dev' if action=='dev' else action+'_'+profile
    adapter=sha(ROOT/c['output_dir']/'adapter/adapter_model.safetensors') if action in ('adapter','dev') else None
    if receipt['config']!=str(config_path) or receipt['condition']!=condition or receipt['inputs']!=inputs or receipt['source_sha256']!=sha(source) or receipt['adapter_sha256']!=adapter:raise ValueError('Evaluation identity differs')
    if receipt['rows_sha256']!=sha(rows) or receipt['metrics_sha256']!=sha(output) or receipt['evaluator_sha256']!=sha(ROOT/'scripts/evaluate_lamp8b.py'):raise ValueError('Evaluation files changed')
    if value['condition']!=condition or any(not math.isfinite(v) or v<0 for v in value['resources'].values()):raise ValueError('Invalid evaluation condition/resources')
    records=read_rows(source);items=read_rows(rows)
    if action=='dev':
        if value['status']!='complete_full1500_native_dev' or len(items)!=1500 or [str(r['id']) for r in records]!=[str(r['id']) for r in items]:raise ValueError('Complete ordered1500 dev required')
        if any(not math.isfinite(r['loss']) or r['loss']<0 or r['supervised_tokens']<=0 for r in items):raise ValueError('Invalid dev tokens/loss')
        tokens=sum(r['supervised_tokens'] for r in items);nll=sum(r['loss']*r['supervised_tokens'] for r in items)/tokens
        if value['supervised_tokens']!=tokens or value['token_weighted_nll']!=nll or value['mean_record_loss']!=sum(r['loss'] for r in items)/1500:raise ValueError('Recomputed dev NLL differs')
        if value['perplexity_status']=='finite' and not math.isclose(value['token_weighted_perplexity'],math.exp(nll)):raise ValueError('Dev perplexity differs')
    else:
        d.prediction_rows(records,items)
        if value['status']!='complete_full1496_native_generation' or value['quality']!=d.quality(items) or value['hit_generation_limit_count']!=sum(p['reached_max_new_tokens'] for p in items):raise ValueError('Full original corpus metrics differ')
        if any(not isinstance(p['generated_tokens'],int) or not 1<=p['generated_tokens']<=128 or p['reached_max_new_tokens']!=(p['generated_tokens']==128) for p in items):raise ValueError('Generation budget evidence invalid')
    return value

def audit(config_path):
    c=d.load(config_path);rows=validate_config(c);inputs=inputs_snapshot(c,config_path);run=ROOT/c['output_dir'];summary=d.load(run/'training_summary.json')
    if summary['status']!='completed_verified' or summary['inputs']!=inputs or summary['counts']!=dict(train=500,dev=1500,test=1496) or summary['completed_optimizer_steps']!=128:raise ValueError('Training budget/inputs incomplete')
    if d.load(run/'run_inputs.json')!=inputs or d.load(run/'run_config.json')!=dict(c,output_dir=str(run)):raise ValueError('Run/config inputs changed')
    final=run/'checkpoints/checkpoint-128';inventory=verify_checkpoint(final,inputs);state=d.load(final/'trainer_state.json');best=scheduled_best(state['log_history'])
    if state['global_step']!=128 or summary['final_checkpoint']!=inventory or summary['best_step']!=best['step'] or summary['best_dev_loss']!=best['eval_loss']:raise ValueError('Final state/dev selection differs')
    best_path=run/'checkpoints'/f"checkpoint-{best['step']}"
    if Path(summary['best_checkpoint']).resolve()!=best_path.resolve() or Path(state['best_model_checkpoint']).resolve()!=best_path.resolve():raise ValueError('Wrong selected checkpoint')
    verify_checkpoint(best_path,inputs);adapter=sha(run/'adapter/adapter_model.safetensors')
    if adapter!=summary['adapter_sha256'] or adapter!=sha(best_path/'adapter_model.safetensors'):raise ValueError('Export differs from selected checkpoint')
    progress=read_rows(run/'progress.jsonl');dev=[(r['step'],r['logs']['eval_loss']) for r in progress if 'eval_loss' in r.get('logs',{})]
    if dev!=[(r['step'],r['eval_loss']) for r in state['log_history'] if 'eval_loss' in r]:raise ValueError('Progress/dev checkpoint history differs')
    if len([r for r in progress if 'loss' in r.get('logs',{})])!=128:raise ValueError('Complete128 step curve required')
    sessions_receipt=d.load(run/'training_sessions.json');sessions=sessions_receipt['sessions']
    originals=[]
    for rel,h in sessions_receipt['files_sha256'].items():
        if sha(ROOT/rel)!=h:raise ValueError('Session record changed')
        originals.append(d.load(ROOT/rel))
    if originals!=sessions or sessions[-1]['status']!='completed' or any(r['status']!='paused' for r in sessions[:-1]) or len({r['inputs_sha256'] for r in sessions})!=1:raise ValueError('Ordered cumulative sessions invalid')
    costs=dict(worker_seconds_all_sessions=sum(s['worker_seconds'] for s in sessions),trainer_window_seconds_all_sessions=sum(s['metrics']['elapsed_seconds_this_session'] for s in sessions),peak_allocated_bytes_all_sessions=max(s['metrics']['peak_allocated_bytes'] for s in sessions),peak_reserved_bytes_all_sessions=max(s['metrics']['peak_reserved_bytes'] for s in sessions),sessions=len(sessions))
    if any(not math.isfinite(v) or v<=0 for v in costs.values()):raise ValueError('Invalid cumulative costs')
    generation={p:audit_evaluation(config_path,'adapter',p,run/'evaluation'/(p+'.json'),inputs) for p in ('no_profile','profile')};dev=audit_evaluation(config_path,'dev','profile',run/'evaluation/full_dev.json',inputs)
    return dict(status='full_gpu_state_generation_and_selected_dev_audited_cpu_pending',model=c['model_key'],precision=c['quantization'],seed=c['seed'],train_records=500,dev_records=1500,test_records=1496,optimizer_steps=128,dev_evaluations=8,best_step=best['step'],best_dev_loss=best['eval_loss'],adapter_sha256=adapter,summary_sha256=sha(run/'training_summary.json'),generation=generation,selected_dev=dev,resources=costs,trainable_parameters=summary['trainable_parameters'],limits='GPU audit is not semantic/BERTScore/original bootstrap or whole-project completion')

def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();value=audit(a.config)
    if a.output.exists():
        if d.load(a.output)!=value:raise ValueError('Existing audit differs')
    else:d.fresh(a.output,value)

if __name__=='__main__':main()
