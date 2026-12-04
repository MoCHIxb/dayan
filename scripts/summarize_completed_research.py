"""Export aggregate-only research interpretation; never train, rescore, or change frozen evidence."""
import csv
import hashlib
import json
import statistics as st
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
LAMP=ROOT/'experiments/lamp8b_local_evaluation_v1'
BANK=ROOT/'experiments/private_transfer/cloud_analysis_review_20261201'
RESAMPLE=ROOT/'experiments/private_transfer/resampling_review_20261201/analysis.json'
FOLLOW=ROOT/'experiments/private_transfer/followup_statistics_review_20261201/results.json'
CENTROID=BANK/'centroid_baselines.json'
DATE='2026-12-03'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
def summary(values):
 assert len(values)==3 and all(__import__('math').isfinite(x) for x in values)
 return dict(mean=st.mean(values),sample_sd=st.stdev(values),n=3)
def table(headers,rows):return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|']+['|'+'|'.join(map(str,row))+'|' for row in rows])
def f(x,n=2):return f'{x:.{n}f}'
def pm(x,n=2):return f"{f(x['mean'],n)} ± {f(x['sample_sd'],n)}"
def main():
 v=read(LAMP/'final_results.json');state=read(LAMP/'execution_state.json');manifest=read(LAMP/'local_manifest.json')
 assert state['stage']==v['status']=='complete_lamp8b12_full_evaluation_audited'
 assert sha(LAMP/'final_results.json')==state['result_sha256'] and v['inputs']==manifest['inputs']
 import analyze_lamp8b_campaign as source
 for job in source.jobs(LAMP):
  receipt=read(LAMP/'receipts'/(job['name']+'.json'));p=LAMP/receipt['result']
  assert p.resolve().is_relative_to(LAMP.resolve()) and sha(p)==receipt['result_sha256']
  assert receipt['inputs']==v['inputs'] and receipt['job']==job
  value=read(p);source.validate_job(job,value);assert value==v['all_cpu_results'][job['name']]
 cells=[];intervals=[];direct=[]
 for cell in v['gpu']['cells']:
  m,q=cell['model'],cell['precision'];runs=[r for r in v['gpu']['runs'] if (r['model'],r['precision'])==(m,q)];assert len(runs)==3
  semantic=next(c for c in v['semantic_three_seed_cells'] if (c['model'],c['precision'])==(m,q))
  c=dict(model=m,precision=q,seeds=cell['seeds'],generation=cell['generation'],bert_f1={k:x['f1'] for k,x in semantic['conditions'].items()},baseline={p:{'quality':b['quality'],'hit_generation_limit_count':b['hit_generation_limit_count']} for p,b in v['gpu']['baselines'][m][q].items()},resources=cell['resources'],token_weighted_dev_nll=cell['token_weighted_dev_nll'],token_weighted_dev_perplexity=summary([r['selected_dev']['token_weighted_perplexity'] for r in runs]))
  c['style_mae']={p:{k:summary([r['generation'][p]['quality']['style_feature_mae'][k] for r in runs]) for k in runs[0]['generation'][p]['quality']['style_feature_mae']} for p in ('profile','no_profile')}
  c['generation_cap_count']={p:[r['generation'][p]['hit_generation_limit_count'] for r in runs] for p in ('profile','no_profile')}
  c['copy']={condition:{group:summary([v['all_cpu_results'][f'{m}_{q}_r16_a32_s{s}_copy']['conditions'][condition][group]['exact_history_rate'] for s in cell['seeds']]) for group in ('all','reference_in_history','reference_not_in_history')} for condition in ('base_no_profile','base_profile','adapter_no_profile','adapter_profile')}
  c['error_strata']={group:{k:summary([v['all_cpu_results'][f'{m}_{q}_r16_a32_s{s}_errors'][group][k]['lora_delta_with_profile'] for s in cell['seeds']]) for k in v['all_cpu_results'][f'{m}_{q}_r16_a32_s{cell["seeds"][0]}_errors'][group]} for group in ('by_reference_length','by_original_profile_size')}
  c['per_seed_rougeL_wins_ties_losses']=[dict(seed=s,**v['all_cpu_results'][f'{m}_{q}_r16_a32_s{s}_errors']['pairwise']['lora_effect_with_profile']) for s in cell['seeds']]
  cells.append(c)
  for s in cell['seeds']:
   stem=f'{m}_{q}_r16_a32_s{s}';b=v['all_cpu_results'][stem+'_bootstrap'];semantic_job=v['all_cpu_results'][stem+'_bertscore']
   intervals.append(dict(model=m,precision=q,seed=s,corpus_contrasts=b['contrasts'],bert_f1_contrasts=semantic_job['f1_contrasts']))
   if q=='nf4':direct.append(dict(model=m,training_seed=s,bootstrap_seed=v['all_cpu_results'][stem+'_vs_bf16']['seed'],**v['all_cpu_results'][stem+'_vs_bf16']))
 limits=['Fixed LaMP500 training,1500 dev,1496 test; three optimization seeds, no resampling of users/training data.','Nominal per-comparison intervals, no multiplicity correction; zero-crossing is not equivalence.','Original corpus_score bootstrap retained; no seed pooling and no new statistics computed by this exporter.','BERTScore, surface style and copying do not prove factual correctness, deep personal style or no forgetting.','Imported metadata and predictions audited; full checkpoint/optimizer binaries not downloaded or independently replayed locally.','4B versus8B differs in protocol/context/platform; not a causal parameter-scale or GPU comparison.']
 lamp=dict(date=DATE,status='complete_aggregate_interpretation_audited',source_result_sha256=sha(LAMP/'final_results.json'),archive_sha256=v['inputs']['archive_sha256'],trainings=12,test_records=1496,dev_records=1500,cpu_jobs=54,original_corpus_bootstraps=18,cells=cells,per_seed_intervals=intervals,nf4_minus_bf16=direct,limits=limits)
 write(ROOT/'results/lamp8b_campaign_results.json',lamp)
 csvs={}
 for name in ('main_cells','sample_size_cells'):
  with (BANK/(name+'.csv')).open(encoding='utf-8-sig',newline='') as file:csvs[name]=list(csv.DictReader(file))
 assert len(csvs['main_cells'])==89 and len(csvs['sample_size_cells'])==12
 draws=read(RESAMPLE);follow=read(FOLLOW)
 combined=dict(date=DATE,status='completed_campaigns_interpreted',scope='Research-first cross-backbone PEFT, real small samples, objective multidimensional evaluation',banking=dict(main_unique_trainings=445,new_sample_size_trainings=45,data_resampling_trainings=12,total_unique_trainings=502,card10_only=True,train_sizes=[50,100,200,500],dev=100,test=400,cells=csvs),lightweight_reference=dict(algorithm='TF-IDF centroid',test_records=400,macro_f1={k:r['macro_f1'] for k,r in read(CENTROID).items()},interpretation='500 frozen reference rechecked;50/100/200 later same-algorithm descriptive references, not LLM model costs'),resampling={k:draws[k] for k in ('archive_sha256','cells','across_draws','evidence_limit')},followup_statistics={k:follow[k] for k in ('archive_sha256','results','fewshot_summary','limits')},lamp=dict(aggregate_path='results/lamp8b_campaign_results.json',aggregate_sha256=sha(ROOT/'results/lamp8b_campaign_results.json'),new_trainings=12,old4b_results_preserved=True),total_new_cloud_trainings_in_current_mainline=514,limits=limits+['Qwen375 full grid, Mistral35 and Phi35 anchors: unequal hyperparameter search, not architecture-only causality.','BANKING500 fixed sample study plus independent draw study; fixed128 updates are unequal epochs/tokens.','BANKING cloud original-file audit plus local export cross-check, not all raw originals imported.','No new human/paid-judge/large general-ability matrix; code license remains unassigned.'],source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in [LAMP/'final_results.json',BANK/'main_cells.csv',BANK/'sample_size_cells.csv',RESAMPLE,FOLLOW,CENTROID]})
 write(ROOT/'results/completed_research_summary.json',combined)
 rows=[]
 for c in cells:
  r=c['resources'];rows.append([c['model'],c['precision'],f(c['baseline']['profile']['quality']['bleu']),pm(c['generation']['profile']['bleu']),f(c['bert_f1']['base_profile']['mean'],4),pm(c['bert_f1']['adapter_profile'],4),f(r['peak_allocated_bytes_all_sessions']['mean']/2**30),f(r['worker_seconds_all_sessions']['mean']/60)])
 doc=['# LaMP两基座完整结果与项目综合分析',f'\n日期：{DATE}。本轮GPU12训练、32组完整1496生成、12组完整1500 dev及本地54项评价已完成；18项原始corpus_score配对bootstrap各2000次。最终私有结果SHA256：`'+sha(LAMP/'final_results.json')+'`。\n', '## 完整性与证据范围','包内成员、32套预测ID/原参考、原corpus指标、128步/8dev曲线、最佳和终点checkpoint元数据、全1500 dev NLL及68GPU收据已本地核查；54CPU收据/结果与最终文件逐项一致。未下载权重/optimizer，不能称本地重放全状态。BANKING采用云端原文件审计加本地小包交叉核验，二进制精简边界保留。\n','## 生成质量、语义与训练成本',table(['模型','精度','基座画像BLEU','微调画像BLEU均值±SD','基座BERT F1','微调BERT F1均值±SD','峰值GiB','worker分钟'],rows),'\n表中三种子SD与测试重采样区间不同。BERTScore为roberta-large、参考IDF及rescale的原实现；不是事实正确率。allocated是PyTorch进程峰值，worker含训练内部dev/保存，不含全部生成/后处理。\n','完整1500条开发集上选中模型的token加权PPL三种子均值：'+ '；'.join(c['model']+'/'+c['precision']+' '+f(c['token_weighted_dev_perplexity']['mean'],3) for c in cells)+'。仅同模型分词器内解释，没有未适配dev对照，不能据此证明通用能力保持。', '## 配对统计：不是只比较均值']
 doc.append(table(['模型','精度','种子','画像微调减画像基座BLEU','名义95%区间'],[[x['model'],x['precision'],x['seed'],f(x['corpus_contrasts']['bleu']['lora_effect_with_profile']['observed']),f"[{f(x['corpus_contrasts']['bleu']['lora_effect_with_profile']['ci95_low'])}, {f(x['corpus_contrasts']['bleu']['lora_effect_with_profile']['ci95_high'])}]" ] for x in intervals]))
 assert all(x['corpus_contrasts']['bleu']['lora_effect_with_profile']['ci95_low']>0 and x['bert_f1_contrasts']['lora_effect_with_profile']['ci95_low']>0 for x in intervals)
 doc += ['\n12个逐种子BLEU与BERTScore改进名义区间均在0以上，支持在该固定测试集上参考/语义相似度改善。没有多重比较校正，不能推广为任意用户、事实正确或无遗忘。画像收益与LoRA收益的交互并非所有种子为正，尤其Qwen有负值；不能仅以两个因素各自有效推断稳定正向协同。\n','## NF4与BF16的权衡',table(['模型','训练种子','NF4减BF16 BLEU','名义95%区间'],[[x['model'],x['training_seed'],f(x['contrasts']['bleu']['observed']),f"[{f(x['contrasts']['bleu']['ci95_low'])}, {f(x['contrasts']['bleu']['ci95_high'])}]" ] for x in direct])]
 for m in ('qwen3_8b','mistral7b'):
  bf=next(x for x in cells if (x['model'],x['precision'])==(m,'none'));nf=next(x for x in cells if (x['model'],x['precision'])==(m,'nf4'));memory=100*(1-nf['resources']['peak_allocated_bytes_all_sessions']['mean']/bf['resources']['peak_allocated_bytes_all_sessions']['mean']);time=100*(nf['resources']['worker_seconds_all_sessions']['mean']/bf['resources']['worker_seconds_all_sessions']['mean']-1);delta=nf['generation']['profile']['bleu']['mean']-bf['generation']['profile']['bleu']['mean'];doc.append(f'\n{m}：NF4 allocated峰值减少{memory:.1f}%，训练worker耗时增加{time:.1f}%，画像BLEU均值差{delta:+.2f}。')
 doc+=['\nQwen三项BLEU区间跨0；Mistral三项一正、一负、一跨0，NF4三种子BLEU SD2.44高于BF16的1.63。不能把均值接近写成无损、等效或种子稳定。\n','## 画像、复制、长度与失败样本',table(['模型','精度','基座画像整句复制%','微调画像复制%','排除43题后的微调复制%','基座长度MAE','微调长度MAE','画像输出达128上限数/种子'],[[c['model'],c['precision'],f(100*c['copy']['base_profile']['all']['mean']),f(100*c['copy']['adapter_profile']['all']['mean']),f(100*c['copy']['adapter_profile']['reference_not_in_history']['mean']),f(c['baseline']['profile']['quality']['style_feature_mae']['length']),f(c['style_mae']['profile']['length']['mean']),'/'.join(map(str,c['generation_cap_count']['profile']))] for c in cells]),'\n复制分母为1496；参考本身出现在历史中的43题与剩余1453题分开。整句复制不是错误率；排除43题后仍有历史复制，不能将提高全部解释为深层风格。Qwen长度MAE变差，Mistral改善，表层特征不一致。达到生成上限是受输出预算约束的风险标记，不直接等于错误或确定截断；保持原128，不事后改预算。','\n按逐条ROUGE-L，画像微调相对画像基座每个种子仍有109至455条退步；整体收益不代表所有样本都改善。参考长度/历史数量分层均值、逐种子胜平负和全部表层MAE见机器聚合；不公开原错误案例文本。\n','## 与BANKING实验综合：能够回答什么','BANKING502次唯一训练，加本轮LaMP12，共514次当前云端主线训练（不重复计算500条复用15次，不含历史4B及范围外8次）。Qwen网格细致研究参数响应，Mistral/Phi锚点检验共同配方；不称三模型同等网格。','\nBANKING共同BF16 F1为93.41/95.02/94.02%；三套提示对照显示Mistral/Phi收益方向较一致，Qwen原强提示的条件区间跨0。50/100/200/500样本量实验与三次真实抽样表明数据量、样本组成和优化随机性共同影响结果；固定128更新不等于相同epoch/token。','\nLaMP补充生成任务证据：两基座的微调参考/语义指标均提高，不能以BANKING单一短标签分类代表个性化生成。共同结论是任务相关的质量、资源、随机性权衡，而非新LoRA算法、跨领域普适最优或参数规模因果。\n','## 交付与未覆盖范围','完整聚合见results/lamp8b_campaign_results.json和results/completed_research_summary.json；原协议20/24/65/66/69/74/77与所有原统计保持。主观盲评、付费judge、大规模通用能力矩阵继续暂缓。未证明无遗忘、事实正确或深层个人风格；不需要为收尾自动增加训练。报告按大学生研究项目结题要求交付；代码许可证未指定，GitHub维护不等于正式开源发行。']
 (ROOT/'docs/78_completed_experiment_analysis.md').write_text('\n\n'.join(doc)+'\n',encoding='utf-8',newline='\n')
 print('Verified54 receipts; exported aggregate-only LaMP and combined evidence,12 intervals,6 direct contrasts; no model/statistical rerun.')
if __name__=='__main__':main()
