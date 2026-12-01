# Independent real-data resampling version; frozen predecessor is unchanged.
"""Read-only full-state and full400 scoring audit for research_banking_v2."""
import argparse
import json
import math
from pathlib import Path
from personal_llm_data.personal_data import sha,read_rows
from personal_llm_data.banking77 import score_intents
from train_research_resampling import ROOT,validate_config,inputs_snapshot,verify_checkpoint

def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def derived_perplexity(loss):
    if not math.isfinite(loss) or loss<0:raise ValueError('Finite nonnegative dev NLL required')
    try:return dict(value=math.exp(loss),status='finite')
    except OverflowError:return dict(value=None,status='overflow_log_loss_retained')

def scheduled_best(history):
    evaluations=[r for r in history if 'eval_loss' in r]
    if len(evaluations)!=8 or [r['step'] for r in evaluations]!=list(range(16,129,16)) or any(not math.isfinite(r['eval_loss']) for r in evaluations):
        raise ValueError('Eight ordered finite complete dev evaluations required')
    losses=[r for r in history if 'loss' in r]
    if {r['step'] for r in losses}!=set(range(1,129)) or any(not math.isfinite(r['loss']) for r in losses):raise ValueError('Missing/nonfinite step loss evidence')
    return min(evaluations,key=lambda r:(r['eval_loss'],r['step']))

def audit_evaluation(config_path,condition,output,inputs=None):
    config=load(config_path);validate_config(config);inputs=inputs or inputs_snapshot(config,config_path)
    receipt=load(output.with_suffix('.receipt.json'));value=load(output)
    source=ROOT/'data/processed/banking77_8b_v1/fewshot_test.jsonl' if condition=='fewshot' else ROOT/config['data_dir']/'test.jsonl'
    pred=output.with_suffix('.predictions.jsonl')
    if receipt['condition']!=condition or receipt['inputs']!=inputs or receipt['source_sha256']!=sha(source) or receipt['config']!=str(config_path):raise ValueError('Evaluation inputs/condition differ')
    if receipt['predictions_sha256']!=sha(pred) or receipt['metrics_sha256']!=sha(output) or receipt['evaluator_sha256']!=sha(ROOT/'scripts/evaluate_research_resampling.py'):raise ValueError('Evaluation evidence changed')
    adapter=sha(ROOT/config['output_dir']/'adapter/adapter_model.safetensors') if condition=='adapter' else None
    if receipt['adapter_sha256']!=adapter:raise ValueError('Wrong adapter identity')
    rows=read_rows(source)
    if len(rows)!=400 or len({r['id'] for r in rows})!=400:raise ValueError('Full400 required')
    score=score_intents(rows,read_rows(pred))
    if value['status']!='complete_full400_scored' or value['condition']!=condition or value['quality']!=score:raise ValueError('Recomputed quality differs')
    if any(not math.isfinite(v) or v<0 for v in value['resources'].values()):raise ValueError('Invalid generation resources')
    return value

def audit(config_path):
    config=load(config_path);rows=validate_config(config);inputs=inputs_snapshot(config,config_path);run=ROOT/config['output_dir']
    summary=load(run/'training_summary.json')
    if summary['status']!='completed_verified' or summary['inputs']!=inputs or summary['counts']!={k:len(v) for k,v in rows.items()} or summary['completed_optimizer_steps']!=128:raise ValueError('Training budget/inputs incomplete')
    if load(run/'run_inputs.json')!=inputs or load(run/'run_config.json')!=dict(config,output_dir=str(run)):raise ValueError('Run configuration changed')
    final=run/'checkpoints/checkpoint-128';inventory=verify_checkpoint(final,inputs)
    state=load(final/'trainer_state.json')
    if state['global_step']!=128 or summary['final_checkpoint']!=inventory:raise ValueError('Final full state differs')
    best=scheduled_best(state['log_history'])
    if summary['best_step']!=best['step'] or summary['best_dev_loss']!=best['eval_loss']:raise ValueError('Dev selection differs')
    best_path=run/'checkpoints'/f"checkpoint-{best['step']}"
    if Path(summary['best_checkpoint']).resolve()!=best_path.resolve() or Path(state['best_model_checkpoint']).resolve()!=best_path.resolve():raise ValueError('Wrong selected checkpoint')
    verify_checkpoint(best_path,inputs)
    adapter=sha(run/'adapter/adapter_model.safetensors')
    if adapter!=summary['adapter_sha256'] or adapter!=sha(best_path/'adapter_model.safetensors'):raise ValueError('Export differs from selected adapter')
    actual_logs=read_rows(run/'progress.jsonl')
    logged=[r for r in actual_logs if 'eval_loss' in r.get('logs',{})]
    if [(r['step'],r['logs']['eval_loss']) for r in logged]!=[(r['step'],r['eval_loss']) for r in state['log_history'] if 'eval_loss' in r]:raise ValueError('Progress/dev state mismatch')
    evaluation=audit_evaluation(config_path,'adapter',run/'evaluation/adapter.json',inputs)
    session_receipt=load(run/'training_sessions.json');sessions=session_receipt['sessions']
    if not sessions or sessions[-1]['status']!='completed' or any(item['status']!='paused' for item in sessions[:-1]):raise ValueError('Complete ordered training sessions required')
    original_sessions=[]
    for relative,expected in session_receipt['files_sha256'].items():
        if sha(ROOT/relative)!=expected:raise ValueError('Session evidence changed')
        original_sessions.append(load(ROOT/relative))
    if original_sessions!=sessions or len({item['inputs_sha256'] for item in sessions})!=1:raise ValueError('Session inventory/input mismatch')
    if any(not math.isfinite(item['worker_seconds']) or item['worker_seconds']<=0 for item in sessions):raise ValueError('Invalid session timing')
    cumulative=dict(worker_seconds_all_sessions=sum(item['worker_seconds'] for item in sessions),trainer_window_seconds_all_sessions=sum(item['metrics']['elapsed_seconds_this_session'] for item in sessions),peak_allocated_bytes_all_sessions=max(item['metrics']['peak_allocated_bytes'] for item in sessions),peak_reserved_bytes_all_sessions=max(item['metrics']['peak_reserved_bytes'] for item in sessions),sessions=len(sessions))
    return dict(cumulative_training_resources=cumulative,status='research_training_and_full_test_audited',model_key=config['model_key'],recipe_id=config['recipe_id'],rank=config['lora_r'],alpha=config['lora_alpha'],quantization=config['quantization'],seed=config['seed'],data_selection_seed=config['data_selection_seed'],train_records=config['train_size'],dev_records=100,test_records=400,optimizer_steps=128,dev_evaluations=8,best_step=best['step'],best_dev_loss=best['eval_loss'],dev_perplexity=derived_perplexity(best['eval_loss'])['value'],dev_perplexity_status=derived_perplexity(best['eval_loss'])['status'],adapter_sha256=adapter,training_summary_sha256=sha(run/'training_summary.json'),quality=evaluation['quality'],generation_resources=evaluation['resources'],training_resources={k:summary[k] for k in ('trainable_parameters','total_parameters','elapsed_seconds_this_session','peak_allocated_bytes','peak_reserved_bytes','device')},cost_limitations='Training wall time/peak describe final session; resumed runs must also consult retained attempt logs. Allocated/reserved are process measures, not total board memory.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=audit(a.config);a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps(dict(status=result['status'],model=result['model_key'],recipe=result['recipe_id'])))

if __name__=='__main__':main()
