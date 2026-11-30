"""Independent nested-data and canonical configuration contract for45 new BF16 runs."""
import collections
import copy
import json
from pathlib import Path
from personal_llm_data.personal_data import sha,read_rows,verify_prepared
from personal_llm_data.text_safety import verify_automated_audit
import research_grid
ROOT=Path(__file__).resolve().parents[1]
SPEC=ROOT/'configs/research_sample_size_v1/protocol.json'
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def spec():return load(SPEC)
def condition_name(c):return f"{c['model_key']}_n{c['train_size']}_none_r16_a32_s{c['seed']}"
def canonical_config(model,size,seed):
    d=spec()
    if model not in d['models'] or size not in d['new_sizes'] or seed not in d['training_seeds']:raise ValueError('Outside new45 BF16 conditions;500 must be reused')
    result=research_grid.config(model,'none',16,32,seed)
    result.update(protocol_id=d['protocol_id'],train_size=size,data_dir=d['derived_data']+f'/n{size}')
    result['output_dir']=d['output_root']+'/runs/'+condition_name(result)+'/run'
    return result

def configs():
    d=spec()
    for key in d['models']:
        for size in reversed(d['new_sizes']):
            for seed in d['training_seeds']:yield canonical_config(key,size,seed)

def config_path(c):return Path(spec()['output_root'])/'configs'/(condition_name(c)+'.json')
def fresh(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def frozen_parents():
    for relative,expected in spec()['frozen_parent_sha256'].items():
        if sha(ROOT/relative)!=expected:raise ValueError('Frozen scientific parent changed: '+relative)

def source_rows():
    d=spec();source=ROOT/d['source_data'];verify_prepared(source)
    # The validator intentionally returns only id/group/messages for model use.
    # Read the verified original bytes again to retain intent/provenance metadata.
    rows={split:read_rows(source/(split+'.jsonl')) for split in ('train','dev','test')}
    expected=load(ROOT/'repro/banking77_assets.json')['data_sha256']
    for split in ('train','dev','test'):
        if sha(source/(split+'.jsonl'))!=expected['n500/'+split+'.jsonl']:raise ValueError('Original official-selected records changed')
    if {k:len(v) for k,v in rows.items()}!=dict(train=500,dev=100,test=400):raise ValueError('Incomplete source splits')
    labels=set(rows['train'][i]['intent'] for i in range(10))
    if len(labels)!=10:raise ValueError('Interleaved ten-class source required')
    for size in d['sizes']:
        if collections.Counter(r['intent'] for r in rows['train'][:size])!={lab:size//10 for lab in labels}:raise ValueError('Unbalanced nested source prefix')
    return rows

def view_manifest(size,rows,hashes):
    m=copy.deepcopy(load(ROOT/spec()['source_data']/'manifest.json'))
    m.update(counts={k:len(v) for k,v in rows.items()},files_sha256=hashes,
        automated_near_duplicate_review=verify_automated_audit(rows,dict(method='source_prompt_character5_jaccard_v1',threshold=.9)),
        label_counts={k:dict(collections.Counter(r['intent'] for r in v)) for k,v in rows.items()},
        independent_prompt_groups={k:len({r['source_group'] for r in v}) for k,v in rows.items()},
        derived_from=dict(protocol_id=spec()['protocol_id'],source_directory=spec()['source_data'],source_files_sha256={split+'.jsonl':sha(ROOT/spec()['source_data']/(split+'.jsonl')) for split in rows},train_prefix_records=size,synthetic_records=0))
    return m

def prepare_data():
    source=source_rows();directory=ROOT/spec()['derived_data'];source_dir=ROOT/spec()['source_data']
    if directory.exists():return verify_data()
    directory.mkdir(parents=True,exist_ok=False)
    for size in spec()['new_sizes']:
        target=directory/f'n{size}';target.mkdir();rows=dict(source,train=source['train'][:size]);hashes={}
        for split in ('train','dev','test'):
            payload=(source_dir/(split+'.jsonl')).read_bytes()
            if split=='train':payload=b''.join(payload.splitlines(keepends=True)[:size])
            path=target/(split+'.jsonl')
            with path.open('xb') as f:f.write(payload)
            hashes[path.name]=sha(path)
        fresh(target/'manifest.json',view_manifest(size,rows,hashes))
    return verify_data()

def verify_data():
    source=source_rows();directory=ROOT/spec()['derived_data'];result={}
    for size in spec()['new_sizes']:
        target=directory/f'n{size}';verify_prepared(target)
        rows={split:read_rows(target/(split+'.jsonl')) for split in ('train','dev','test')}
        if rows!=dict(source,train=source['train'][:size]):raise ValueError('Derived data not exact original prefix/shared dev/test')
        hashes={split+'.jsonl':sha(target/(split+'.jsonl')) for split in rows}
        if load(target/'manifest.json')!=view_manifest(size,rows,hashes):raise ValueError('Derived manifest/provenance changed')
        for split in ('dev','test'):
            if (target/(split+'.jsonl')).read_bytes()!=(ROOT/spec()['source_data']/(split+'.jsonl')).read_bytes():raise ValueError('Shared evaluation bytes changed')
        expected=b''.join((ROOT/spec()['source_data']/'train.jsonl').read_bytes().splitlines(keepends=True)[:size])
        if (target/'train.jsonl').read_bytes()!=expected:raise ValueError('Original record bytes changed')
        result[str(size)]={k:len(v) for k,v in rows.items()}
    return result

def materialize():
    for c in configs():
        p=ROOT/config_path(c)
        if p.exists():
            if load(p)!=c:raise ValueError('Existing new config differs')
        else:fresh(p,c)
