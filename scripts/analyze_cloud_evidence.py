"""Read-only CPU audit/analysis of retained BANKING evidence; no model loading or training."""
import argparse
from collections import Counter,defaultdict
from contextlib import contextmanager
import csv
import gzip
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import tarfile
import time
from personal_llm_data.personal_data import read_rows
from personal_llm_data.banking77 import LABELS,score_intents
from personal_llm_data.classification import parse_label
from audit_research_grid import scheduled_best
import run_research_analysis as parent
import run_reduced_backbones as reduced
import run_research_sample_size as supplement
import research_sample_size as sizes
ROOT=Path(__file__).resolve().parents[1]
RECOVERED='qwen3_8b_none_r64_a16_s20261205'
BINARY_NAMES={'adapter_model.safetensors','optimizer.pt','scheduler.pt','rng_state.pth'}

def require(condition,message):
    if not condition:raise ValueError(message)
def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path,value):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def stats(values):
    require(bool(values),'Empty summary');return dict(mean=statistics.mean(values),sample_sd=statistics.stdev(values) if len(values)>1 else None,n=len(values))

class Reader:
    def __init__(self,root):self.root=Path(root).resolve();self.cache={};self.json_cache={};self.rows_cache={};self.bytes_hashed=0;self.next_progress=8*2**30
    def path(self,relative):
        p=Path(relative);require(not p.is_absolute() and '..' not in p.parts,'Out-of-root evidence reference');return self.root/p
    def signature(self,path):
        s=path.stat();return (s.st_size,s.st_mtime_ns,s.st_ctime_ns)
    def sha(self,path):
        path=Path(path).absolute();require(path.is_relative_to(self.root),'Evidence outside repository');key=path.relative_to(self.root).as_posix();sig=self.signature(path)
        if key in self.cache:
            require(self.cache[key]['signature']==sig,'Evidence changed during analysis: '+key);return self.cache[key]['sha256']
        digest=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(8*1024**2),b''):digest.update(chunk)
        require(self.signature(path)==sig,'Evidence changed while hashing: '+key)
        self.cache[key]=dict(sha256=digest.hexdigest(),bytes=sig[0],signature=sig);self.bytes_hashed+=sig[0]
        if self.bytes_hashed>=self.next_progress:print(json.dumps(dict(stage='hashing_retained_inputs',gib_read=round(self.bytes_hashed/2**30,1),files=len(self.cache))),flush=True);self.next_progress+=8*2**30
        return digest.hexdigest()
    def expect(self,path,expected):require(self.sha(path)==expected,'Checksum mismatch: '+str(path))
    def json(self,path):
        path=Path(path);path=path if path.is_absolute() else self.path(path);self.sha(path)
        if path not in self.json_cache:self.json_cache[path]=load(path)
        return self.json_cache[path]
    def rows(self,path):
        path=Path(path);path=path if path.is_absolute() else self.path(path);self.sha(path)
        if path not in self.rows_cache:self.rows_cache[path]=read_rows(path)
        return self.rows_cache[path]
    def stable(self):
        for name,record in self.cache.items():require(self.signature(self.root/name)==record['signature'],'Evidence changed during analysis: '+name)
    def inventory(self):return {name:{k:v for k,v in record.items() if k!='signature'} for name,record in sorted(self.cache.items())}


def invalid_reason(text):
    if not isinstance(text,str) or not text.strip():return 'empty_or_nontext'
    def unique(pairs):
        result={}
        for key,value in pairs:
            if key in result:raise ValueError('duplicate')
            result[key]=value
        return result
    try:value=json.loads(text,object_pairs_hook=unique)
    except ValueError as error:
        if str(error)=='duplicate':return 'duplicate_json_key'
        return 'markdown_fence_or_prose' if '```' in text else 'not_valid_json'
    if not isinstance(value,dict):return 'json_not_object'
    if set(value)!={'label'}:return 'wrong_json_keys'
    if not isinstance(value['label'],str):return 'label_not_string'
    if value['label'] not in LABELS:return 'unknown_label'
    return 'valid'


def removed_binary(run,local):
    p=Path(local);checkpoint=len(p.parts)==3 and p.parts[0]=='checkpoints' and p.parts[1].startswith('checkpoint-') and p.parts[1][11:].isdigit() and p.name in BINARY_NAMES
    export=p.as_posix()=='adapter/adapter_model.safetensors'
    require(not p.is_absolute() and '..' not in p.parts and (checkpoint or export),'Unapproved missing binary');return run/p


def retention(reader,cfg,cfg_path,tool):
    run=reader.path(cfg['output_dir']);plan=reader.json(run/'retention/plan.json');complete=reader.json(run/'retention/complete.json')
    require(complete['status']=='analysis_evidence_retained_binaries_pruned_after_full_audit','Retention incomplete')
    reader.expect(run/'retention/plan.json',complete['plan_sha256']);reader.expect(reader.path(tool),complete['tool_sha256'])
    reader.expect(cfg_path,plan['config_sha256']);require(plan['run_path']==cfg['output_dir'],'Retention path differs')
    policy='configs/research_sample_size_v1/protocol.json' if cfg['protocol_id']=='research_sample_size_v1' else 'configs/research_banking_v2/analysis_retention.json';reader.expect(reader.path(policy),plan['policy_sha256'])
    for local,expected in plan['kept_sha256'].items():
        require(not Path(local).is_absolute() and '..' not in Path(local).parts,'Out-of-run retained path');reader.expect(run/local,expected)
    for local in plan['removed']:require(not removed_binary(run,local).exists(),'Pruned binary unexpectedly present')
    require(complete['removed_bytes']==sum(r['bytes'] for r in plan['removed'].values()),'Deletion byte ledger differs')
    return plan


def verify_stage(reader,stage,control,current_digest,plans):
    receipt=reader.json(control/'receipts'/(stage['name']+'.json'))
    require(receipt['command']==stage['command'] and receipt['inputs_sha256']==current_digest and set(receipt['outputs'])==set(stage['outputs']),'Stage command/input identity differs: '+stage['name'])
    for relative,expected in receipt['outputs'].items():
        path=reader.path(relative)
        if path.exists():reader.expect(path,expected)
        else:
            require(stage['config'] is not None,'Unrecorded missing stage output');cfg=reader.json(reader.path(stage['config']));run=reader.path(cfg['output_dir']);require(path.is_relative_to(run),'Missing output outside owned run');local=path.relative_to(run).as_posix();removed_binary(run,local)
            plan=plans[cfg['output_dir']];require(plan['removed'].get(local,{}).get('sha256')==expected,'Missing output not justified by deletion ledger')
    if stage.get('config') and 'rank64_probe_sha256' in receipt:
        cfg=reader.json(reader.path(stage['config']));reader.expect(reader.path('experiments/research_banking_v2/rank64_probe')/(cfg['model_key']+'_'+cfg['quantization'])/'complete.json',receipt['rank64_probe_sha256'])


def verify_snapshot(reader,cfg,cfg_path,snapshot):
    reader.expect(cfg_path,snapshot['config_sha256'])
    require(snapshot['python']==platform.python_version(),'Python version differs from recorded run')
    for package,expected in snapshot['runtime'].items():require(version(package)==expected,'Recorded runtime differs: '+package)
    for name,expected in snapshot['code_sha256'].items():reader.expect(reader.path(name),expected)
    for name,expected in snapshot['data_sha256'].items():reader.expect(reader.path(cfg['data_dir'])/name,expected)
    model=reader.path(cfg['model_name_or_path']);require({p.name for p in model.iterdir() if p.is_file()}==set(snapshot['model_sha256']),'Model asset inventory differs')
    for name,expected in snapshot['model_sha256'].items():reader.expect(model/name,expected)


def checkpoint(reader,run,path,snapshot,plan):
    receipt=reader.json(path/'personal_checkpoint_receipt.json');require(receipt['inputs']==snapshot,'Checkpoint inputs differ');inventory=receipt['checkpoint']
    expected_files=BINARY_NAMES|{'adapter_config.json','trainer_state.json'};require(set(inventory['files_sha256'])==expected_files,'Incomplete recorded checkpoint inventory')
    for name,expected in inventory['files_sha256'].items():
        file=path/name
        if file.exists():reader.expect(file,expected)
        else:
            local=file.relative_to(run).as_posix();removed_binary(run,local);require(plan['removed'].get(local,{}).get('sha256')==expected,'Checkpoint deletion hash differs')
    state=reader.json(path/'trainer_state.json');require(state['global_step']==inventory['step'],'Checkpoint step differs');return inventory,state


def evaluate(reader,cfg,cfg_path,condition,path,snapshot,plan=None):
    receipt=reader.json(path.with_suffix('.receipt.json'));value=reader.json(path)
    source=reader.path('data/processed/banking77_8b_v1/fewshot_test.jsonl') if condition=='fewshot' else reader.path(cfg['data_dir'])/'test.jsonl'
    require(receipt['condition']==condition and receipt['inputs']==snapshot and receipt['config']==str(cfg_path.relative_to(reader.root)),'Evaluation input/config identity differs')
    reader.expect(source,receipt['source_sha256']);reader.expect(path,receipt['metrics_sha256']);reader.expect(path.with_suffix('.predictions.jsonl'),receipt['predictions_sha256'])
    tool='scripts/evaluate_research_samples.py' if cfg['protocol_id']=='research_sample_size_v1' else 'scripts/evaluate_research_grid.py';reader.expect(reader.path(tool),receipt['evaluator_sha256'])
    records=reader.rows(source);predictions=reader.rows(path.with_suffix('.predictions.jsonl'));require(len(records)==400,'Full400 required');quality=score_intents(records,predictions)
    require(value['condition']==condition and value['status']=='complete_full400_scored' and value['quality']==quality,'Recomputed classification metrics differ')
    require(all(math.isfinite(v) and v>=0 for v in value['resources'].values()),'Invalid generation resource values')
    if condition=='adapter':
        run=reader.path(cfg['output_dir']);summary=reader.json(run/'training_summary.json');require(receipt['adapter_sha256']==summary['adapter_sha256'],'Evaluation adapter identity differs')
        adapter=run/'adapter/adapter_model.safetensors'
        if adapter.exists():reader.expect(adapter,summary['adapter_sha256'])
        else:require(plan['removed'].get('adapter/adapter_model.safetensors',{}).get('sha256')==summary['adapter_sha256'],'Export deletion hash differs')
    else:require(receipt['adapter_sha256'] is None,'Baseline contains adapter')
    reasons=Counter(invalid_reason(p.get('prediction')) for p in predictions)
    diagnostics=dict(reasons=dict(reasons),invalid_with_catalog_label_substring=sum(parse_label(p.get('prediction'),LABELS) is None and any(label in (p.get('prediction') or '') for label in LABELS) for p in predictions),interpretation='Strict original scores unchanged; substrings do not prove semantic correctness; no per-example text or IDs exported')
    return value,diagnostics


def audit_run(reader,cfg,cfg_path,plan,control,current_digest):
    run=reader.path(cfg['output_dir']);n=cfg.get('train_size',500);snapshot=reader.json(run/'run_inputs.json');verify_snapshot(reader,cfg,cfg_path,snapshot)
    summary=reader.json(run/'training_summary.json');record=reader.json(run/'audit.json')
    require(record['status']=='research_training_and_full_test_audited','Original run was not audited')
    require({split:len(reader.rows(reader.path(cfg['data_dir'])/(split+'.jsonl'))) for split in ('train','dev','test')}==dict(train=n,dev=100,test=400),'Actual source split coverage differs')
    require(record==plan['original_audit'],'Original audit differs from retention snapshot')
    require(reader.json(run/'run_config.json')==dict(cfg,output_dir=str(run)),'Saved run config differs')
    require(summary['status']=='completed_verified' and summary['inputs']==snapshot and summary['counts']==dict(train=n,dev=100,test=400) and summary['completed_optimizer_steps']==128,'Incomplete training or splits')
    label=sizes.condition_name(cfg) if n!=500 else parent.name(cfg)
    origin=reader.json(control/'origins'/(label+'.json'));require(origin==dict(config_sha256=reader.sha(cfg_path),run_path=cfg['output_dir'],inputs_sha256=current_digest),'Owned-run provenance differs')
    inventory,state=checkpoint(reader,run,run/'checkpoints/checkpoint-128',snapshot,plan);require(state['global_step']==128 and inventory==summary['final_checkpoint'],'Final128 state differs')
    best=scheduled_best(state['log_history']);require((best['step'],best['eval_loss'])==(summary['best_step'],summary['best_dev_loss']),'Dev selection differs')
    best_path=run/'checkpoints'/f"checkpoint-{best['step']}";require(Path(summary['best_checkpoint'])==best_path and Path(state['best_model_checkpoint'])==best_path,'Best path differs')
    best_inventory,_=checkpoint(reader,run,best_path,snapshot,plan);require(best_inventory['files_sha256']['adapter_model.safetensors']==summary['adapter_sha256'],'Selected/exported identity differs')
    progress=reader.rows(run/'progress.jsonl');evaluations=[r for r in progress if 'eval_loss' in r.get('logs',{})]
    require([(r['step'],r['logs']['loss']) for r in progress if 'loss' in r.get('logs',{})]==[(r['step'],r['loss']) for r in state['log_history'] if 'loss' in r],'Progress/training-loss state differs')
    require(all(math.isfinite(float(r['logs'][k])) for r in progress for k in ('loss','grad_norm','eval_loss') if k in r.get('logs',{})),'Nonfinite learning curve')
    require([(r['step'],r['logs']['eval_loss']) for r in evaluations]==[(r['step'],r['eval_loss']) for r in state['log_history'] if 'eval_loss' in r],'Progress/dev state differs')
    sessions=reader.json(run/'training_sessions.json');original=[reader.json(reader.path(p)) for p in sessions['files_sha256']]
    for p,expected in sessions['files_sha256'].items():reader.expect(reader.path(p),expected)
    require(original==sessions['sessions'] and original and original[-1]['status']=='completed' and all(r['status']=='paused' for r in original[:-1]),'Training session history differs')
    require(all(r['inputs_sha256']==current_digest and math.isfinite(r['worker_seconds']) and r['worker_seconds']>0 for r in original),'Session input/cost differs')
    cumulative=dict(worker_seconds_all_sessions=sum(r['worker_seconds'] for r in original),trainer_window_seconds_all_sessions=sum(r['metrics']['elapsed_seconds_this_session'] for r in original),peak_allocated_bytes_all_sessions=max(r['metrics']['peak_allocated_bytes'] for r in original),peak_reserved_bytes_all_sessions=max(r['metrics']['peak_reserved_bytes'] for r in original),sessions=len(original))
    require(record['cumulative_training_resources']==cumulative and record['training_summary_sha256']==reader.sha(run/'training_summary.json'),'Audit resources/hash differ')
    value,diagnostics=evaluate(reader,cfg,cfg_path,'adapter',run/'evaluation/adapter.json',snapshot,plan)
    require(record['quality']==value['quality'] and record['generation_resources']==value['resources'],'Audit/test summary differs')
    require((record['train_records'],record['dev_records'],record['test_records'],record['optimizer_steps'],record['dev_evaluations'])==(n,100,400,128,8),'Audit coverage differs')
    require(record['adapter_sha256']==summary['adapter_sha256'] and record['best_step']==best['step'] and record['best_dev_loss']==best['eval_loss'],'Audit selection/adapter differs')
    resource={k:summary[k] for k in ('trainable_parameters','total_parameters','elapsed_seconds_this_session','peak_allocated_bytes','peak_reserved_bytes','device')};require(record['training_resources']==resource,'Training cost summary differs')
    incomplete=label==RECOVERED or (run/'maintenance_recovery.json').exists() or sessions.get('maintenance_interruption',{}).get('full_training_cost_incomplete',False)
    if incomplete and (run/'maintenance_recovery.json').exists():reader.json(run/'maintenance_recovery.json')
    enriched=dict(record,condition=label,train_size=n,cost_incomplete=incomplete)
    return enriched,progress,diagnostics


def flatten_cell(records):
    seeds={r['seed'] for r in records};require(seeds==set(sizes.spec()['training_seeds']) and len(records)==5,'Complete five-seed group required')
    first=records[0];valid=[r for r in records if not r['cost_incomplete']]
    return dict(model=first['model_key'],precision=first['quantization'],rank=first['rank'],alpha=first['alpha'],train_size=first['train_size'],seed_count=5,macro_f1_mean=statistics.mean(r['quality']['macro_f1'] for r in records),macro_f1_sample_sd=statistics.stdev(r['quality']['macro_f1'] for r in records),accuracy_mean=statistics.mean(r['quality']['accuracy'] for r in records),invalid_rate_mean=statistics.mean(r['quality']['invalid_rate'] for r in records),minimum_class_recall_mean=statistics.mean(r['quality']['minimum_class_recall'] for r in records),cost_valid_seeds=len(valid),train_worker_minutes_mean=statistics.mean(r['cumulative_training_resources']['worker_seconds_all_sessions'] for r in valid)/60 if valid else None,peak_allocated_gib_mean=statistics.mean(r['cumulative_training_resources']['peak_allocated_bytes_all_sessions'] for r in valid)/2**30 if valid else None)


def grouped(records,keys):
    groups=defaultdict(list)
    for r in records:groups[tuple(r[k] for k in keys)].append(r)
    return [flatten_cell(rs) for _,rs in sorted(groups.items())]

def descriptive_comparisons(main_records,sample_records,baselines):
    result=[]
    def add(model,label,left,right):
        require(set(left)==set(right)==set(sizes.spec()['training_seeds']),'Comparison needs identical five seeds')
        differences=[100*(left[seed]-right[seed]) for seed in sizes.spec()['training_seeds']]
        result.append(dict(model=model,comparison=label,mean_difference_pp=statistics.mean(differences),sample_sd_pp=statistics.stdev(differences),seed_differences_pp=';'.join(f'{v:.8f}' for v in differences),interpretation='descriptive paired optimization seeds; not test-resample CI or significance'))
    for model in sizes.spec()['models']:
        reference={r['seed']:r['quality']['macro_f1'] for r in main_records if r['model_key']==model and r['quantization']=='none' and r['rank']==16 and r['alpha']==32}
        for mode in ('nf4','int8'):
            left={r['seed']:r['quality']['macro_f1'] for r in main_records if r['model_key']==model and r['quantization']==mode and r['rank']==16 and r['alpha']==32};add(model,mode+'_minus_bf16_r16_a32',left,reference)
        add(model,'bf16_adapter_minus_bf16_fewshot',reference,{seed:baselines[model]['none_fewshot']['quality']['macro_f1'] for seed in reference})
        if sample_records:
            for n in (50,100,200):
                left={r['seed']:r['quality']['macro_f1'] for r in sample_records if r['model_key']==model and r['train_size']==n};add(model,f'n{n}_minus_n500_bf16_r16_a32',left,reference)
    return result


def write_csv(path,rows):
    require(bool(rows),'Empty CSV export')
    with Path(path).open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def report_text(main_cells,sample_cells,baselines,diagnostics,cost_exclusions,centroids):
    lines=['# 云端CPU证据核验与分析','', '主范围445组及12套LLM基线已按当前留存文件逐项核验；已删除二进制仅依据删除前哈希与保留账本验证，不宣称可重放。分析不训练、不加载模型、不改原状态或评分算法。','', '## 共同r16/Alpha32质量与资源','','|模型|精度|Macro-F1均值±种子SD/%|allocated GiB|训练worker分钟|','|---|---|---:|---:|---:|']
    for c in main_cells:
        if c['rank']==16 and c['alpha']==32:lines.append(f"|{c['model']}|{c['precision']}|{c['macro_f1_mean']*100:.2f} ± {c['macro_f1_sample_sd']*100:.2f}|{c['peak_allocated_gib_mean']:.2f}|{c['train_worker_minutes_mean']:.2f}|")
    lines+=['','## 基线与异常','','|模型|基线|Macro-F1/%|无效输出|','|---|---|---:|---:|']
    for model,values in baselines.items():
        for name,value in values.items():lines.append(f"|{model}|{name}|{value['quality']['macro_f1']*100:.2f}|{value['quality']['invalid_outputs']}/400|")
    lines+=['','无效输出原因计数见diagnostics.json；该诊断不更改原严格评分。标签字符串出现在无效输出中不等于语义正确，也不能单凭格式统计认定量化错误的根因。','','## 样本量结果','','|模型|训练条数|Macro-F1均值±种子SD/%|','|---|---:|---:|']
    for c in sample_cells:lines.append(f"|{c['model']}|{c['train_size']}|{c['macro_f1_mean']*100:.2f} ± {c['macro_f1_sample_sd']*100:.2f}|")
    if not sample_cells:lines.append('本次scope=main，未审计新增样本量结果。')
    lines+=['','## CPU轻量参照','','|训练条数|TF-IDF质心Macro-F1/%|','|---|---:|']
    for n,value in centroids.items():lines.append(f"|{n}|{value['macro_f1']*100:.2f}|")
    lines+=['','TF-IDF沿用原train-only字符3-gram质心函数；500条重算必须与原已保存结果一致，其他档为本次新增CPU描述性参照，不伪称历史冻结结果。','','## 解释边界','','- 主网格89个五种子单元；Qwen全网格，Mistral/Phi仅七个预定锚点。未选680条件与范围外8个历史结果不计入主分析。','- 置信区间或显著性检验未新增；CSV中的SD是五个优化种子的样本标准差，不是测试重采样区间。LaMP原corpus_score统计未运行或改变。','- Rank/Alpha网格已观察测试集；最高测试分只能探索性展示，不能事后确认普适最优。','- 固定128更新不是固定epoch或token，数据分割固定，不能把种子当独立数据集。','- 训练成本排除不完整检修条件，具体条件：'+(', '.join(cost_exclusions) if cost_exclusions else '无')+'。显存为allocated进程峰值，非整机显存。','- 本次分析包不含客户文本、逐条预测、逐条测试ID、权重或优化器状态。原件仍保留云端；小包不是原始证据的异地备份。']
    return '\n'.join(lines)+'\n'


def execute(scope,output):
    import fcntl
    output=Path(output).resolve();require(output.is_relative_to((ROOT/'experiments/cloud_analysis_v1').resolve()),'Output must be under experiments/cloud_analysis_v1')
    with (ROOT/'experiments/research_banking_v2/pipeline.lock').open('a+b') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);output.mkdir(parents=True,exist_ok=False)
        save(output/'execution_state.json',dict(stage='running_read_only_cpu_analysis',scope=scope))
        try:analyze(scope,output)
        except BaseException as error:
            save(output/'failure.json',dict(status='failed_preserved',error_type=type(error).__name__,message=str(error)));parent.write_json(output/'execution_state.json',dict(stage='failed_preserved',error_type=type(error).__name__));raise


def analyze(scope,output):
    reader=Reader(ROOT);reader.sha(Path(__file__));reader.sha(ROOT/'scripts/cloud/analyze_evidence_cpu.sh');started=time.monotonic();curves=[];records=[];diagnostics={};plans={}
    current=parent.inputs();original=reader.json(parent.OUT/'manifest.json');current_digest=parent.digest(current)
    require(original==dict(inputs=current,inputs_sha256=current_digest,stages=parent.stages()),'Original manifest/runtime inputs changed')
    for relative,expected in current['files_sha256'].items():reader.expect(reader.path(relative),expected)
    summary=reader.json(reduced.SCOPE_DIR/'all_results.json');state=reader.json(reduced.SCOPE_DIR/'execution_state.json');scope_manifest=reader.json(reduced.SCOPE_DIR/'manifest.json')
    require(state==dict(status='complete_reduced_scope_analysis_evidence_verified',scope='all',audited_trainings=445,target_trainings=445),'Main445 not complete')
    require(summary['status']==state['status'] and len(summary['runs'])==445,'Main summary incomplete')
    require(scope_manifest==dict(original_inputs_sha256=current_digest,scope_spec_sha256=reader.sha(reduced.SPEC),dispatcher_sha256=reader.sha(Path(reduced.__file__)),conditions=[parent.name(c) for c in reduced.subset_conditions()],original_full_manifest_retained=True,scope_reduction_authorized_by_owner=True),'Operational scope manifest changed')
    for i,cfg in enumerate(reduced.subset_conditions(),1):
        cfg_path=reader.path(parent.grid.config_path(cfg));require(reader.json(cfg_path)==cfg,'Main canonical config changed');plan=retention(reader,cfg,cfg_path,'scripts/compact_research_grid.py');plans[cfg['output_dir']]=plan
        record,progress,diag=audit_run(reader,cfg,cfg_path,plan,parent.OUT,current_digest)
        matches=[r for r in summary['runs'] if (r['model_key'],r['quantization'],r['rank'],r['alpha'],r['seed'])==(cfg['model_key'],cfg['quantization'],cfg['lora_r'],cfg['lora_alpha'],cfg['seed'])]
        require(matches==[{k:v for k,v in record.items() if k not in ('condition','train_size','cost_incomplete')}],'Main aggregate differs from raw evidence')
        records.append(record);append_curves(curves,record,progress)
        if diag['reasons'].get('valid',0)!=400:diagnostics[record['condition']]=diag
        if i%25==0:print(json.dumps(dict(stage='main_runs_audited',completed=i,total=445)),flush=True)
    for stage in reduced.subset_stages():verify_stage(reader,stage,parent.OUT,current_digest,plans)
    baselines={}
    for model in sizes.spec()['models']:
        baselines[model]={}
        for mode,variant in [('none','zero'),('none','fewshot'),('nf4','zero'),('int8','zero')]:
            cfg=parent.representative(model,mode);cfg_path=reader.path(parent.grid.config_path(cfg));snapshot=reader.json(parent.baseline_path(model,mode,variant).with_suffix('.receipt.json'))['inputs'];verify_snapshot(reader,cfg,cfg_path,snapshot)
            value,diag=evaluate(reader,cfg,cfg_path,variant,reader.path(parent.baseline_path(model,mode,variant)),snapshot)
            require(value==summary['baselines'][model][mode+'_'+variant],'Baseline differs from raw prediction scores');baselines[model][mode+'_'+variant]=value;diagnostics['baseline_'+model+'_'+mode+'_'+variant]=diag
    require(parent.aggregate(summary['runs'],baselines)==summary['cells'],'Main five-seed aggregate cells differ')
    main_records=list(records);sample_records=[];sample_summary=None
    if scope=='all':
        sizes.verify_data();new_current=supplement.inputs();new_digest=parent.digest(new_current);manifest=reader.json(supplement.OUT/'manifest.json')
        require(manifest==dict(inputs=new_current,inputs_sha256=new_digest,stages=supplement.stages()),'Supplement frozen manifest changed')
        for relative,expected in new_current['files_sha256'].items():reader.expect(reader.path(relative),expected)
        sample_summary=reader.json(supplement.OUT/'results.json');sample_state=reader.json(supplement.OUT/'execution_state.json');require(sample_state['stage']=='complete_sample_size60_audited','Sample-size supplement not complete');reader.expect(supplement.OUT/'results.json',sample_state['results_sha256'])
        reused=reader.json(supplement.OUT/'reuse500.json');require(reused['old_inputs_sha256']==current_digest,'Reuse input identity differs')
        for relative,expected in reused['source_sha256'].items():reader.expect(reader.path(relative),expected)
        for i,cfg in enumerate(sizes.configs(),1):
            cfg_path=reader.path(sizes.config_path(cfg));require(reader.json(cfg_path)==cfg,'New canonical config changed');plan=retention(reader,cfg,cfg_path,'scripts/compact_research_samples.py');plans[cfg['output_dir']]=plan
            record,progress,diag=audit_run(reader,cfg,cfg_path,plan,supplement.OUT,new_digest);sample_records.append(record);records.append(record);append_curves(curves,record,progress)
            if diag['reasons'].get('valid',0)!=400:diagnostics[record['condition']]=diag
            if i%15==0:print(json.dumps(dict(stage='new_sample_runs_audited',completed=i,total=45)),flush=True)
        for stage in supplement.stages():verify_stage(reader,stage,supplement.OUT,new_digest,plans)
        anchors=[r for r in main_records if r['quantization']=='none' and r['rank']==16 and r['alpha']==32];require(len(anchors)==15,'Missing reused500 anchors');sample_records+=anchors
        for r in sample_records:
            matches=[x for x in sample_summary['runs'] if x['model_key']==r['model_key'] and x['train_size']==r['train_size'] and x['seed']==r['seed']]
            require(len(matches)==1 and {k:v for k,v in matches[0].items() if k not in ('train_size','reused_from')}=={k:v for k,v in r.items() if k not in ('condition','train_size','cost_incomplete')},'Sample-size aggregate differs from raw evidence')
        require(len(sample_summary['runs'])==60 and len(sample_records)==60,'Expected60 sample-size conditions')
        expected_cells=[]
        for model in sizes.spec()['models']:
            reference={r['seed']:r for r in sample_records if r['model_key']==model and r['train_size']==500}
            for n in sizes.spec()['sizes']:
                cell_records=[r for r in sample_records if r['model_key']==model and r['train_size']==n]
                expected_cell=dict(model=model,train_size=n,seeds=sorted(r['seed'] for r in cell_records))
                for metric in ('macro_f1','accuracy','minimum_class_recall','invalid_rate'):expected_cell[metric]=parent.summary_statistics([r['quality'][metric] for r in cell_records])
                expected_cell['worker_seconds']=parent.summary_statistics([r['cumulative_training_resources']['worker_seconds_all_sessions'] for r in cell_records])
                expected_cell['peak_allocated_bytes']=parent.summary_statistics([r['cumulative_training_resources']['peak_allocated_bytes_all_sessions'] for r in cell_records])
                expected_cell['paired_seed_macro_f1_difference_vs_n500']=parent.summary_statistics([r['quality']['macro_f1']-reference[r['seed']]['quality']['macro_f1'] for r in cell_records])
                expected_cell['best_dev_loss']=parent.summary_statistics([r['best_dev_loss'] for r in cell_records]);expected_cells.append(expected_cell)
        require(expected_cells==sample_summary['cells'],'Sample-size five-seed aggregate cells differ')

    from intent_baselines import centroid_predictions
    centroid={}
    for n in ([50,100,200,500] if scope=='all' else [500]):
        data=ROOT/'data/processed/banking77_8b_v1/n500' if n==500 else sizes.ROOT/sizes.spec()['derived_data']/f'n{n}'
        train=reader.rows(data/'train.jsonl');test=reader.rows(data/'test.jsonl');require(len(train)==n,'Centroid train size differs');predictions=centroid_predictions(train,test);quality=score_intents(test,predictions)
        if n==500:require(predictions==reader.rows(parent.OUT/'centroid.predictions.jsonl') and quality==reader.json(parent.OUT/'centroid.json'),'Original centroid baseline differs')
        centroid[str(n)]=quality
    main_cells=grouped(main_records,['model_key','quantization','rank','alpha']);sample_cells=grouped(sample_records,['model_key','train_size']) if sample_records else []
    require(len(main_cells)==89 and len(sample_cells)==(12 if scope=='all' else 0),'Cell coverage incomplete')
    contrasts=descriptive_comparisons(main_records,sample_records,baselines)
    write_csv(output/'paired_seed_differences.csv',contrasts)
    reader.stable();write_csv(output/'main_cells.csv',main_cells)
    if sample_cells:write_csv(output/'sample_size_cells.csv',sample_cells)
    with gzip.open(output/'training_curves.csv.gz','wt',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(curves[0]));writer.writeheader();writer.writerows(curves)
    save(output/'main_results_verified.json',summary)
    if sample_summary:save(output/'sample_size_results_verified.json',sample_summary)
    save(output/'diagnostics.json',diagnostics);save(output/'centroid_baselines.json',centroid)
    exclusions=[r['condition'] for r in records if r['cost_incomplete']]
    (output/'report.md').write_text(report_text(main_cells,sample_cells,baselines,diagnostics,exclusions,centroid),encoding='utf-8')
    ledger=reader.inventory();save(output/'source_inventory.json',ledger)
    audit=dict(status='complete_read_only_cpu_analysis',scope=scope,main_trainings=445,new_sample_trainings=45 if scope=='all' else 0,sample_conditions_including_reuse=60 if scope=='all' else 0,baselines=12,source_files_hashed=len(ledger),source_bytes_hashed_once=reader.bytes_hashed,elapsed_seconds=time.monotonic()-started,cost_excluded_conditions=exclusions,analysis_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),limitations='Retained files and original scores audited; missing binary files checked against original pruning ledger, not regenerated; descriptive statistics, no new bootstrap or significance claim; no raw text/example IDs/predictions exported.')
    finish_export(output,audit)


def finish_export(output,audit):
    save(output/'audit.json',audit);parent.write_json(output/'execution_state.json',dict(stage='complete_read_only_cpu_analysis',scope=audit['scope']))
    archive=output/'dayan-cloud-analysis.tar.gz'
    with tarfile.open(archive,'w:gz',compresslevel=1) as tar:
        for p in sorted(output.iterdir()):
            if p!=archive and p.is_file():tar.add(p,arcname=p.name)
    digest=hashlib.sha256(archive.read_bytes()).hexdigest();(output/'dayan-cloud-analysis.tar.gz.sha256').write_text(digest+'  '+archive.name+'\n',encoding='ascii')
    print(json.dumps(dict(status=audit['status'],archive=str(archive),bytes=archive.stat().st_size,sha256=digest)),flush=True)


def append_curves(target,record,progress):
    for event in progress:
        logs=event.get('logs',{})
        if not any(k in logs for k in ('loss','eval_loss')):continue
        target.append(dict(condition=record['condition'],model=record['model_key'],precision=record['quantization'],rank=record['rank'],alpha=record['alpha'],train_size=record['train_size'],seed=record['seed'],step=event['step'],loss=logs.get('loss'),grad_norm=logs.get('grad_norm'),eval_loss=logs.get('eval_loss'),learning_rate=logs.get('learning_rate'),epoch=logs.get('epoch')))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['plan','run'],default='plan',nargs='?');p.add_argument('--scope',choices=['main','all'],default='all');p.add_argument('--output',type=Path);a=p.parse_args()
    if a.action=='plan':print(json.dumps(dict(executable=False,cpu_only=True,scope=a.scope,main_trainings=445,new_sample_trainings=45 if a.scope=='all' else 0,full_test_per_condition=400,export='aggregate tables, all training curves, diagnostics counts and source hashes; no weights/raw text/example predictions',new_bootstrap=False)));return
    require(platform.system()=='Linux','Run on owner cloud; local tests use isolated CPU fixtures')
    output=a.output or ROOT/'experiments/cloud_analysis_v1'/time.strftime('analysis_%Y%m%d_%H%M%S');execute(a.scope,output)

if __name__=='__main__':main()
