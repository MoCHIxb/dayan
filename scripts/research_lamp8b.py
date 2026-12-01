"""Independent12-run LaMP native campaign; original data and scientific code are immutable."""
import copy
import json
import math
import re
from pathlib import Path
import statistics
from personal_llm_data.personal_data import sha,read_rows
import prepare_lamp8b_followup as original
import research_grid
ROOT=Path(__file__).resolve().parents[1]
SPEC=ROOT/'configs/lamp8b_campaign_v1/protocol.json'
OUT=ROOT/'experiments/lamp8b_campaign_v1'
DATA=ROOT/'data/processed/lamp8b_campaign_v1'

def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def spec():return load(SPEC)
def fresh(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8',newline='\n') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)

def condition_name(c):return f"{c['model_key']}_{c['quantization']}_r16_a32_s{c['seed']}"
def canonical_config(model,mode,seed):
    s=spec()
    fixed=dict(rank=16,alpha=32,max_length=1536,max_new_tokens=128,max_steps=128,eval_steps=16,learning_rate=.0001,gradient_accumulation_steps=16,lora_dropout=.05,train_records=500,dev_records=1500,test_records=1496)
    if any(s[k]!=v for k,v in fixed.items()):raise ValueError('Fixed native LaMP recipe changed; create a separate protocol')
    if model not in s['models'] or mode not in s['quantizations'] or seed not in s['training_seeds']:raise ValueError('Outside the fixed12 LaMP conditions')
    c=research_grid.config(model,mode,16,32,seed);c.update(protocol_id=s['protocol_id'],data_dir=DATA.relative_to(ROOT).as_posix(),train_size=500,max_length=1536,max_new_tokens=128);c['output_dir']=(OUT/'runs'/condition_name(c)/'run').relative_to(ROOT).as_posix();return c

def configs():
    for model in spec()['models']:
        for mode in spec()['quantizations']:
            for seed in spec()['training_seeds']:yield canonical_config(model,mode,seed)

def config_path(c):return (OUT/'configs'/(condition_name(c)+'.json')).relative_to(ROOT)
def baseline_config(model,mode):return canonical_config(model,mode,spec()['training_seeds'][0])
def baseline_path(model,mode,profile):return OUT/'baselines'/(model+'_'+mode)/(profile+'.json')
def frozen_parents():
    for name,expected in spec()['frozen_parent_sha256'].items():
        if sha(ROOT/name)!=expected:raise ValueError('Frozen inherited scientific source changed: '+name)

def prepare_data():
    payload=original.verify_data();mapping={'train.jsonl':'train_500.jsonl','dev.jsonl':'dev.jsonl','test.jsonl':'test.jsonl'};expected={name:payload[src] for name,src in mapping.items()};manifest=dict(protocol_id=spec()['protocol_id'],counts=dict(train=500,dev=1500,test=1496),source_files_sha256=load(original.ASSETS)['files_sha256'],files_sha256={name:__import__('hashlib').sha256(b).hexdigest() for name,b in expected.items()},synthetic_records=0,transform='exact bytes, train_500 renamed train; no retrieval/truncation/label change')
    if DATA.exists():return verify_prepared(DATA)
    DATA.mkdir(parents=True,exist_ok=False)
    for name,b in expected.items():
        with (DATA/name).open('xb') as f:f.write(b)
    fresh(DATA/'manifest.json',manifest);return verify_prepared(DATA)

def verify_prepared(directory):
    directory=Path(directory)
    if directory.resolve()!=DATA.resolve():raise ValueError('Canonical new LaMP data directory required')
    s=load(original.ASSETS);m=load(directory/'manifest.json');result={}
    for split,source,n in [('train','train_500.jsonl',500),('dev','dev.jsonl',1500),('test','test.jsonl',1496)]:
        p=directory/(split+'.jsonl');expected=s['files_sha256'][source]
        if sha(p)!=expected or m['files_sha256'][p.name]!=expected:raise ValueError('Original complete LaMP bytes changed')
        rows=read_rows(p)
        if len(rows)!=n or len({str(r['id']) for r in rows})!=n:raise ValueError('Complete unique LaMP split required')
        result[split]=rows
    if m['protocol_id']!=spec()['protocol_id'] or m['counts']!=dict(train=500,dev=1500,test=1496) or m['source_files_sha256']!=s['files_sha256'] or m['synthetic_records']!=0:raise ValueError('Prepared LaMP provenance changed')
    return result

def materialize():
    for c in configs():
        p=ROOT/config_path(c)
        if p.exists():
            if load(p)!=c:raise ValueError('Canonical config changed')
        else:fresh(p,c)

def prediction_rows(source,predictions,n=1496):
    if len(source)!=n or len(predictions)!=n or len({str(r['id']) for r in source})!=n:raise ValueError('Complete unique source/prediction coverage required')
    if [str(r['id']) for r in source]!=[str(p.get('id')) for p in predictions]:raise ValueError('Ordered original prediction IDs differ')
    for row,pred in zip(source,predictions):
        if pred.get('reference')!=row['messages'][-1]['content'] or not isinstance(pred.get('prediction'),str):raise ValueError('Original reference/prediction differs')
    return predictions

def quality(predictions):
    from rouge_score import rouge_scorer
    from sacrebleu.metrics import BLEU,CHRF
    refs=[p['reference'] for p in predictions];hyps=[p['prediction'] for p in predictions]
    if not refs:raise ValueError('No generation evidence')
    scorer=rouge_scorer.RougeScorer(['rouge1','rouge2','rougeL'],use_stemmer=True);values=[scorer.score(r,h) for r,h in zip(refs,hyps)];errors={}
    for r,h in zip(refs,hyps):
        a,b=style_features(r),style_features(h)
        for k in a:errors.setdefault(k,[]).append(abs(a[k]-b[k]))
    return dict(samples=len(refs),bleu=BLEU(effective_order=True).corpus_score(hyps,[refs]).score,chrf=CHRF().corpus_score(hyps,[refs]).score,rouge1_f=sum(v['rouge1'].fmeasure for v in values)/len(values),rouge2_f=sum(v['rouge2'].fmeasure for v in values)/len(values),rougeL_f=sum(v['rougeL'].fmeasure for v in values)/len(values),exact_match=sum(h==r for h,r in zip(hyps,refs))/len(refs),empty_rate=sum(not h for h in hyps)/len(hyps),style_feature_mae={k:sum(v)/len(v) for k,v in errors.items()})

def summary(values):
    if len(values)!=3 or any(not math.isfinite(v) for v in values):raise ValueError('Three finite optimization-seed values required')
    return dict(mean=statistics.mean(values),sample_sd=statistics.stdev(values),minimum=min(values),maximum=max(values),n=3)


def style_features(text: str) -> dict[str, float]:
    length = max(len(text), 1)
    letters = [char for char in text if char.isalpha()]
    return {
        "length": float(len(text)),
        "exclamation_rate": text.count("!") / length,
        "question_rate": text.count("?") / length,
        "ellipsis_rate": len(re.findall(r"\.{2,}", text)) / length,
        "uppercase_rate": sum(char.isupper() for char in letters) / max(len(letters), 1),
    }


def without_profile(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    task = messages[-1]["content"].split("\n\nTask:\n", 1)[-1]
    return [
        {
            "role": "system",
            "content": "You are a rewriting assistant. Preserve meaning and return only the rewritten tweet without explanation.",
        },
        {"role": "user", "content": f"Task:\n{task}"},
    ]
