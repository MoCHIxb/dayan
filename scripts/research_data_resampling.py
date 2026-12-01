"""Three real-data draws x two sample sizes x two optimization seeds, BF16 Qwen only."""
import collections
import copy
import json
import random
from pathlib import Path
from personal_llm_data.personal_data import sha,read_rows,verify_prepared
from personal_llm_data.text_safety import verify_automated_audit
import research_grid
import research_sample_size as original
ROOT=Path(__file__).resolve().parents[1]
SPEC=ROOT/'configs/research_data_resampling_v1/protocol.json'
load=original.load
fresh=original.fresh

def spec():return load(SPEC)
def condition_name(c):return f"qwen3_8b_d{c['data_selection_seed']}_n{c['train_size']}_none_r16_a32_s{c['seed']}"
def canonical_config(model,size,seed,data_seed):
    d=spec()
    if model!='qwen3_8b' or size not in d['sizes'] or seed not in d['training_seeds'] or data_seed not in d['data_selection_seeds']:raise ValueError('Outside fixed12 real-data conditions')
    c=research_grid.config(model,'none',16,32,seed);c.update(protocol_id=d['protocol_id'],train_size=size,data_selection_seed=data_seed,data_dir=d['derived_data']+f'/d{data_seed}/n{size}');c['output_dir']=d['output_root']+'/runs/'+condition_name(c)+'/run';return c

def configs():
    d=spec()
    for data_seed in d['data_selection_seeds']:
        for n in d['sizes']:
            for seed in d['training_seeds']:yield canonical_config('qwen3_8b',n,seed,data_seed)

def config_path(c):return Path(spec()['output_root'])/'configs'/(condition_name(c)+'.json')
def frozen_parents():
    for rel,digest in spec()['frozen_parent_sha256'].items():
        if sha(ROOT/rel)!=digest:raise ValueError('Frozen science changed: '+rel)

def source_rows():return original.source_rows()
def draw(source,seed):
    if seed not in spec()['data_selection_seeds']:raise ValueError('Unregistered data draw')
    labels=list(dict.fromkeys(r['intent'] for r in source));rng=random.Random(seed);pools={lab:sorted([r for r in source if r['intent']==lab],key=lambda r:r['id']) for lab in labels}
    for pool in pools.values():rng.shuffle(pool)
    return [pools[lab][i] for i in range(10) for lab in labels]

def view_manifest(data_seed,n,rows,hashes):
    m=copy.deepcopy(load(ROOT/spec()['source_data']/'manifest.json'));m.update(counts={s:len(v) for s,v in rows.items()},files_sha256=hashes,automated_near_duplicate_review=verify_automated_audit(rows,dict(method='source_prompt_character5_jaccard_v1',threshold=.9)),label_counts={s:dict(collections.Counter(r['intent'] for r in v)) for s,v in rows.items()},independent_prompt_groups={s:len({r['source_group'] for r in v}) for s,v in rows.items()},derived_from=dict(protocol_id=spec()['protocol_id'],data_selection_seed=data_seed,source_directory=spec()['source_data'],source_files_sha256={s+'.jsonl':sha(ROOT/spec()['source_data']/(s+'.jsonl')) for s in rows},train_records=n,selection='per_class_sorted_ids_python_random_shuffle_then_interleave',synthetic_records=0));return m

def expected_payloads(source,seed,n):
    source_dir=ROOT/spec()['source_data'];raw=(source_dir/'train.jsonl').read_bytes().splitlines(keepends=True);byid={json.loads(line)['id']:line for line in raw};selected=draw(source['train'],seed)[:n]
    return dict(train=b''.join(byid[r['id']] for r in selected),dev=(source_dir/'dev.jsonl').read_bytes(),test=(source_dir/'test.jsonl').read_bytes())

def prepare_data():
    source=source_rows();directory=ROOT/spec()['derived_data']
    if directory.exists():return verify_data()
    directory.mkdir(parents=True,exist_ok=False)
    for seed in spec()['data_selection_seeds']:
        for n in spec()['sizes']:
            target=directory/f'd{seed}/n{n}';target.mkdir(parents=True);hashes={}
            for split,payload in expected_payloads(source,seed,n).items():
                p=target/(split+'.jsonl')
                with p.open('xb') as f:f.write(payload)
                hashes[p.name]=sha(p)
            rows={s:read_rows(target/(s+'.jsonl')) for s in ('train','dev','test')};fresh(target/'manifest.json',view_manifest(seed,n,rows,hashes))
    return verify_data()

def verify_data():
    source=source_rows();result={};sets=[]
    for seed in spec()['data_selection_seeds']:
        selected=draw(source['train'],seed);sets.append({r['id'] for r in selected})
        for n in spec()['sizes']:
            target=ROOT/spec()['derived_data']/f'd{seed}/n{n}';verify_prepared(target);rows={s:read_rows(target/(s+'.jsonl')) for s in ('train','dev','test')}
            if rows!=dict(source,train=selected[:n]):raise ValueError('Resampling view differs')
            for split,payload in expected_payloads(source,seed,n).items():
                if (target/(split+'.jsonl')).read_bytes()!=payload:raise ValueError('Original row bytes/shared evaluation changed')
            hashes={s+'.jsonl':sha(target/(s+'.jsonl')) for s in rows}
            if load(target/'manifest.json')!=view_manifest(seed,n,rows,hashes):raise ValueError('Selection/provenance changed')
            result[f'd{seed}/n{n}']={s:len(v) for s,v in rows.items()}
    if len({tuple(sorted(x)) for x in sets})!=3:raise ValueError('Data draws unexpectedly identical')
    return result

def materialize():
    for c in configs():
        p=ROOT/config_path(c)
        if p.exists():
            if load(p)!=c:raise ValueError('Existing config changed')
        else:fresh(p,c)
