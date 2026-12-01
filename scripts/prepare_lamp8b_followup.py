"""Private byte-preserving LaMP500 transfer and CPU-only native token-budget inventory."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import tarfile
import sys
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/processed/lamp7_bm25_k12'
ASSETS=ROOT/'repro/lamp8b_private_assets.json'
FILES=('dataset_report.json','train_500.jsonl','dev.jsonl','test.jsonl')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
    return h.hexdigest()

def validate_payload(payload):
    spec=json.loads(ASSETS.read_text(encoding='utf-8'))
    if set(payload)!=set(FILES):raise ValueError('Exactly four canonical LaMP files required')
    for name,b in payload.items():
        if hashlib.sha256(b).hexdigest()!=spec['files_sha256'][name]:raise ValueError('Original private LaMP bytes differ: '+name)
    for filename,n in [('train_500.jsonl',500),('dev.jsonl',1500),('test.jsonl',1496)]:
        rows=[json.loads(line) for line in payload[filename].splitlines() if line.strip()]
        if len(rows)!=n or len({r['id'] for r in rows})!=n:raise ValueError('Complete original LaMP split required')
        for row in rows:
            if row['dataset']!='LaMP-7' or [m['role'] for m in row['messages']]!=['system','user','assistant'] or not row['messages'][-1]['content'].strip():raise ValueError('Original LaMP contract differs')
    return spec

def verify_data():
    payload={name:(DATA/name).read_bytes() for name in FILES};validate_payload(payload);return payload

def pack(output):
    payload=verify_data();output=Path(output).resolve()
    if not output.is_relative_to((ROOT/'experiments/private_transfer').resolve()):raise ValueError('Private output only')
    if output.exists() or output.with_name(output.name+'.sha256').exists():raise FileExistsError('Preserve previous transfer')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(output,'w:gz') as t:
        for name in FILES:t.add(DATA/name,arcname=name)
    output.with_name(output.name+'.sha256').write_text(sha(output)+'  '+output.name+'\n',encoding='ascii');print(json.dumps(dict(status='private_lamp_transfer_packaged_no_training',archive=str(output),bytes=output.stat().st_size,sha256=sha(output))))

def import_data(archive):
    archive=Path(archive);expected=archive.with_name(archive.name+'.sha256').read_text(encoding='ascii').split()[0]
    if sha(archive)!=expected:raise ValueError('Transfer hash mismatch')
    with tarfile.open(archive) as t:
        members=t.getmembers()
        if len(members)!=4 or {m.name for m in members}!=set(FILES) or any(not m.isfile() or m.size>16*1024**2 for m in members):raise ValueError('Unexpected private data archive members')
        payload={m.name:t.extractfile(m).read() for m in members}
    validate_payload(payload)
    for name,b in payload.items():
        p=DATA/name
        if p.exists() and p.read_bytes()!=b:raise ValueError('Existing data differs; no overwrite')
    DATA.mkdir(parents=True,exist_ok=True)
    for name,b in payload.items():
        p=DATA/name
        if not p.exists():
            with p.open('xb') as f:f.write(b)
    verify_data();print(json.dumps(dict(status='private_lamp500_1500_1496_original_bytes_verified',training_started=False)))

def preflight(output):
    if platform.system()!='Linux':raise RuntimeError('Native8B CPU inventory on owner cloud')
    from transformers import AutoTokenizer
    from personal_llm_data.research_sft import encode_row
    from deploy_research_models import catalog
    from run_research_followup import prior_inputs
    output=Path(output).resolve()
    if not output.is_relative_to((ROOT/'experiments/lamp8b_followup_v1').resolve()) or output.exists():raise ValueError('New independent LaMP preflight output required')
    payload=verify_data();prior=prior_inputs();report=dict(status='cpu_inventory_only_gpu_unverified',training_ready=False,data_sha256=json.loads(ASSETS.read_text(encoding='utf-8'))['files_sha256'],prior=prior,models={})
    for key in ('qwen3_8b','mistral7b'):
        directory=ROOT/catalog()['models'][key]['directory'];tokenizer=AutoTokenizer.from_pretrained(str(directory),local_files_only=True,trust_remote_code=False);model=dict(splits={},issues=[])
        for split,filename in [('train','train_500.jsonl'),('dev','dev.jsonl'),('test','test.jsonl')]:
            rows=[json.loads(line) for line in payload[filename].splitlines() if line.strip()];lengths=[];prompts=[];targets=[]
            for row in rows:
                try:
                    encoded,prompt=encode_row(tokenizer,row,key,100000,100000);lengths.append(len(encoded['input_ids']));prompts.append(len(prompt));targets.append(len(encoded['input_ids'])-len(prompt))
                except ValueError as e:model['issues'].append(dict(split=split,id=row['id'],error=str(e)))
            model['splits'][split]=dict(expected=len(rows),checked=len(lengths),max_sequence=max(lengths,default=0),max_prompt=max(prompts,default=0),max_target=max(targets,default=0),fits_context={str(n):sum(x<=n for x in lengths) for n in (1536,2048,3072,4096)},fits_target={str(n):sum(x<=n for x in targets) for n in (128,256)})
        report['models'][key]=model
    if any(v['issues'] for v in report['models'].values()):report['status']='cpu_contract_issues_gpu_blocked'
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
    print(json.dumps(dict(status=report['status'],output=str(output),training_ready=False)))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['plan','verify','pack','import','preflight']);p.add_argument('--archive',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if a.action=='plan':print(json.dumps(dict(executable=False,private_counts=dict(train=500,dev=1500,test=1496),models=['qwen3_8b','mistral7b'],proposed_trainings=12,training_runner_ready=False)));return
    if a.action=='verify':verify_data();print(json.dumps(dict(status='original_lamp_data_verified_no_model')))
    elif a.action=='pack':
        if not a.output:p.error('--output required')
        pack(a.output)
    elif a.action=='import':
        if not a.archive:p.error('--archive required')
        import_data(a.archive)
    else:
        if not a.output:p.error('--output required')
        preflight(a.output)

if __name__=='__main__':main()
