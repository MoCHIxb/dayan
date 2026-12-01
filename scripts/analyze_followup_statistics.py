"""Local CPU-only uncertainty analysis of private cloud joint-label counts."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import tarfile

def require(ok,message):
    if not ok:raise ValueError(message)

def extract(archive):
    archive=Path(archive);digest=hashlib.sha256(archive.read_bytes()).hexdigest();side=archive.with_name(archive.name+'.sha256');require(side.exists() and side.read_text(encoding='ascii').split()[0]==digest,'Missing or mismatched download SHA256')
    expected={'paired_patterns.json','fewshot_summary.json','provenance.json'}
    with tarfile.open(archive) as t:
        members=t.getmembers();require(len(members)==3 and {m.name for m in members}==expected and all(m.isfile() and m.size<8*1024**2 for m in members),'Unexpected analysis archive inventory')
        payload={m.name:json.loads(t.extractfile(m).read()) for m in members}
    return payload,digest

def validate(comparison,k):
    rows=comparison['patterns'];require(bool(rows),'Missing paired counts');seen=set();supports=Counter()
    for row in rows:
        values=row['values'];count=row['count'];require(len(values)==11 and all(isinstance(x,int) and not isinstance(x,bool) for x in values),'Expected truth plus two sets of five seed predictions');require(0<=values[0]<k and all(0<=v<=k for v in values[1:]),'Invalid encoded class');require(isinstance(count,int) and not isinstance(count,bool) and count>0,'Invalid pattern count');require(tuple(values) not in seen,'Duplicate pattern');seen.add(tuple(values));supports[values[0]]+=count
    require(supports==Counter({i:40 for i in range(k)}),'Full40 test examples per class required')

def compute(comparison,k,resamples,seed):
    import numpy as np
    validate(comparison,k);require(resamples>=2000,'At least2000 test resamples required');rng=np.random.default_rng(seed)
    values=np.array([r['values'] for r in comparison['patterns']],dtype=np.int32);counts=np.array([r['count'] for r in comparison['patterns']],dtype=np.int32);weights=np.zeros((resamples,len(values)),dtype=np.float64)
    for lab in range(k):
        selected=np.flatnonzero(values[:,0]==lab);weights[:,selected]=rng.multinomial(40,counts[selected]/40,size=resamples)
    truth=values[:,0];observed=counts.astype(np.float64)[None,:]
    def scores(w,pred):
        results=[]
        for s in range(5):
            masks=(pred[:,s,None]==np.arange(k)).astype(np.float64);correct=masks*(truth[:,None]==np.arange(k));tp=w@correct;predicted=w@masks
            results.append((2*tp/(40+predicted)).mean(axis=1))
        return np.stack(results,axis=1)
    lhs=values[:,1:6];rhs=values[:,6:11];diff=(scores(weights,lhs)-scores(weights,rhs)).mean(axis=1)*100
    per_seed=(scores(observed,lhs)-scores(observed,rhs))[0]*100;lower,upper=np.quantile(diff,[.025,.975])
    return dict(model=comparison['model'],comparison=comparison['comparison'],mean_difference_pp=float(per_seed.mean()),optimization_seed_difference_sample_sd_pp=float(per_seed.std(ddof=1)),seed_differences_pp=per_seed.tolist(),conditional_test_percentile95_pp=[float(lower),float(upper)],resamples=resamples,test_records=k*40,interpretation='Exploratory class-stratified paired test CI, five trained seeds held fixed and shared test sampling across all seeds; no seed resampling, no equivalence or multiplicity-adjusted significance claim')

def run(archive,output):
    payload,digest=extract(archive);data=payload['paired_patterns.json'];spec=data['protocol'];require(data['test_records']==400 and len(data['classes'])==10 and len(set(data['classes']))==10,'Unexpected task coverage');require(spec['comparison_count']==24 and len(data['comparisons'])==24,'Expected24 fixed comparisons');require(len({(r['model'],r['comparison']) for r in data['comparisons']})==24,'Repeated comparison');require(set(r['model'] for r in data['comparisons'])==set(spec['models']),'Model coverage differs')
    results=[compute(c,10,spec['bootstrap_resamples'],spec['bootstrap_seed']) for c in data['comparisons']]
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    report=dict(status='complete_local_cpu_conditional_test_bootstrap',archive_sha256=digest,results=results,fewshot_summary=payload['fewshot_summary.json'],provenance=payload['provenance.json'],limits='Test set already observed. Not confirmatory, no adjusted p-values; CI conditional on fixed trained models, not data-subset or optimization-seed population uncertainty. Original LaMP corpus_score code/results untouched.')
    (output/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    lines=['# 本地CPU配对统计补充','','区间仅反映固定模型下的分层测试重采样不确定性；探索性分析，不作显著性或等效性宣称。优化种子SD单独报告，不是联合置信区间。','','|模型|比较（左减右）|均值差pp|种子差值SD pp|条件测试95%区间pp|','|---|---|---:|---:|---|']
    for r in results:lines.append(f"|{r['model']}|{r['comparison']}|{r['mean_difference_pp']:+.3f}|{r['optimization_seed_difference_sample_sd_pp']:.3f}|[{r['conditional_test_percentile95_pp'][0]:+.3f}, {r['conditional_test_percentile95_pp'][1]:+.3f}]|")
    lines+=['','原始LaMP统计未修改。不能把24个名义区间解读为同时覆盖率95%。输入只含私有标签联合计数，不含原文或测试ID；仍不自动发布。','']
    (output/'analysis.md').write_text('\n'.join(lines),encoding='utf-8');print(json.dumps(dict(status=report['status'],output=str(output),comparisons=len(results))))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();run(a.input,a.output)

if __name__=='__main__':main()
