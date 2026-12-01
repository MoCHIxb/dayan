"""CPU fixture regression tests; no formal training, model loads or source changes."""
import ast
import builtins
import hashlib
import importlib
import json
from pathlib import Path
import platform
import subprocess
import symtable
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import analyze_cloud_evidence as a

def dump(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

class CloudAnalysisTests(unittest.TestCase):
    def test_cached_hash_and_mutation_detection(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);p=root/'evidence';p.write_bytes(b'fixture');reader=a.Reader(root)
            self.assertEqual(reader.sha(p),reader.sha(p));self.assertEqual(reader.bytes_hashed,7)
            p.write_bytes(b'fixture changed')
            with self.assertRaises(ValueError):reader.sha(p)
            with self.assertRaises(ValueError):reader.path('../outside')
            with self.assertRaises(ValueError):reader.stable()
    def test_invalid_output_diagnostics_preserve_strict_parser(self):
        label=a.LABELS[0]
        for text,reason in [('', 'empty_or_nontext'),('```json\n{"label":"'+label+'"}\n```','markdown_fence_or_prose'),('{"label":"x","label":"y"}','duplicate_json_key'),('[]','json_not_object'),('{"label":2}','label_not_string'),('{"label":"unknown"}','unknown_label'),('{"label":"'+label+'","extra":true}','wrong_json_keys')]:
            self.assertEqual(a.invalid_reason(text),reason);self.assertIsNone(a.parse_label(text,a.LABELS))
        self.assertEqual(a.invalid_reason(json.dumps({'label':label})),'valid')
    def test_global_names_bound_and_import_does_not_load_models(self):
        source=Path(a.__file__).read_text(encoding='utf-8');table=symtable.symtable(source,a.__file__,'exec');bound=set(vars(a))|set(vars(builtins))
        def inspect(scope):
            for symbol in scope.get_symbols():
                if symbol.is_referenced() and symbol.is_global():self.assertIn(symbol.get_name(),bound)
            for child in scope.get_children():inspect(child)
        for child in table.get_children():inspect(child)
        code="import sys;sys.path[:0]="+repr([str(ROOT/'scripts'),str(ROOT/'src')])+";import analyze_cloud_evidence;assert all(x not in sys.modules for x in ['torch','transformers','peft'])"
        subprocess.run([sys.executable,'-c',code],check=True,capture_output=True)
        for node in ast.walk(ast.parse(source)):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):self.assertNotIn(node.func.attr,('generate','train','from_pretrained'))
    def test_summary_excludes_incomplete_cost_without_dropping_quality(self):
        records=[]
        for i,seed in enumerate(a.sizes.spec()['training_seeds']):records.append(dict(model_key='fixture',quantization='none',rank=16,alpha=32,train_size=500,seed=seed,cost_incomplete=i==0,quality=dict(macro_f1=.9+i*.01,accuracy=.9,invalid_rate=0,minimum_class_recall=.8),cumulative_training_resources=dict(worker_seconds_all_sessions=100000 if i==0 else 60,peak_allocated_bytes_all_sessions=2**30)))
        c=a.flatten_cell(records);self.assertAlmostEqual(c['macro_f1_mean'],.92);self.assertEqual(c['cost_valid_seeds'],4);self.assertEqual(c['train_worker_minutes_mean'],1)
        with self.assertRaises(ValueError):a.flatten_cell(records[:-1])
    def test_cpu_stage_receipt_with_null_probe(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);p=root/'centroid.json';dump(p,{'fixture':True});stage=dict(name='centroid',command=['fixture'],outputs=['centroid.json'],config=None)
            dump(root/'receipts/centroid.json',dict(command=stage['command'],inputs_sha256='digest',outputs={'centroid.json':sha(p)},rank64_probe_sha256=None))
            a.verify_stage(a.Reader(root),stage,root,'digest',{})
    def test_pruned_checkpoint_inventory_and_wrong_deletion_hash(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);run=root/'run';cp=run/'checkpoints/checkpoint-128';cp.mkdir(parents=True);snapshot={'fixture':True}
            dump(cp/'trainer_state.json',{'global_step':128});dump(cp/'adapter_config.json',{})
            expected={name:sha(cp/name) if (cp/name).exists() else 'a'*64 for name in a.BINARY_NAMES|{'trainer_state.json','adapter_config.json'}}
            inventory=dict(step=128,files_sha256=expected);dump(cp/'personal_checkpoint_receipt.json',dict(checkpoint=inventory,inputs=snapshot))
            plan=dict(removed={f'checkpoints/checkpoint-128/{name}':dict(sha256='a'*64) for name in a.BINARY_NAMES})
            self.assertEqual(a.checkpoint(a.Reader(root),run,cp,snapshot,plan)[0],inventory)
            plan['removed']['checkpoints/checkpoint-128/optimizer.pt']['sha256']='b'*64
            with self.assertRaises(ValueError):a.checkpoint(a.Reader(root),run,cp,snapshot,plan)
            for relative in ('../outside.pt','checkpoints/checkpoint-128/trainer_state.json','checkpoints/checkpoint-x/optimizer.pt'):
                with self.assertRaises(ValueError):a.removed_binary(run,relative)
    def test_full400_scores_and_reference_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);cfg=dict(protocol_id='research_banking_v2',data_dir='data/fixture');cfg_path=root/'cfg.json';dump(cfg_path,cfg)
            rows=[dict(id=f'fixture-{i}',messages=[dict(role='assistant',content=json.dumps({'label':a.LABELS[i%10]}))]) for i in range(400)]
            preds=[dict(id=r['id'],reference=r['messages'][-1]['content'],prediction=r['messages'][-1]['content']) for r in rows]
            source=root/'data/fixture/test.jsonl';source.parent.mkdir(parents=True);source.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
            path=root/'baseline.json';pred=path.with_suffix('.predictions.jsonl');pred.write_text(''.join(json.dumps(r)+'\n' for r in preds),encoding='utf-8')
            tool=root/'scripts/evaluate_research_grid.py';tool.parent.mkdir();tool.write_text('fixture only',encoding='utf-8');snapshot={'fixture':True}
            value=dict(status='complete_full400_scored',condition='zero',quality=a.score_intents(rows,preds),resources={'seconds':1})
            dump(path,value);receipt=dict(condition='zero',inputs=snapshot,config='cfg.json',source_sha256=sha(source),metrics_sha256=sha(path),predictions_sha256=sha(pred),evaluator_sha256=sha(tool),adapter_sha256=None);dump(path.with_suffix('.receipt.json'),receipt)
            verified,diag=a.evaluate(a.Reader(root),cfg,cfg_path,'zero',path,snapshot);self.assertEqual(verified,value);self.assertEqual(diag['reasons'],{'valid':400})
            preds[0]['reference']='{"label":"wrong"}';pred.write_text(''.join(json.dumps(r)+'\n' for r in preds),encoding='utf-8');receipt['predictions_sha256']=sha(pred);dump(path.with_suffix('.receipt.json'),receipt)
            with self.assertRaises(ValueError):a.evaluate(a.Reader(root),cfg,cfg_path,'zero',path,snapshot)
    def test_full_retained_run_audit_without_model_loading(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);reader=a.Reader(root)
            cfg=dict(protocol_id='research_sample_size_v1',model_key='qwen3_8b',recipe_id='none_r16_a32',quantization='none',train_size=50,lora_r=16,lora_alpha=32,seed=20261113,output_dir='experiments/fixture/run',model_name_or_path='models/fixture',data_dir='data/fixture')
            cfg_path=root/'cfg.json';dump(cfg_path,cfg);run=root/cfg['output_dir'];run.mkdir(parents=True);data=root/cfg['data_dir'];data.mkdir(parents=True)
            rows={}
            for split,n in [('train',50),('dev',100),('test',400)]:
                rows[split]=[dict(id=f'unit-{split}-{i}',messages=[dict(role='assistant',content=json.dumps({'label':a.LABELS[i%10]}))]) for i in range(n)]
                (data/(split+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows[split]),encoding='utf-8')
            dump(data/'manifest.json',{'unit_fixture_only':True});model=root/cfg['model_name_or_path'];model.mkdir(parents=True);(model/'fixture.safetensors').write_bytes(b'not a model; test only')
            snapshot=dict(python=platform.python_version(),runtime={},config_sha256=sha(cfg_path),data_sha256={p.name:sha(p) for p in data.iterdir()},model_sha256={p.name:sha(p) for p in model.iterdir()},code_sha256={})
            dump(run/'run_inputs.json',snapshot);dump(run/'run_config.json',dict(cfg,output_dir=str(run)))
            history=[];progress=[]
            for step in range(1,129):
                history.append(dict(step=step,loss=.5));progress.append(dict(step=step,logs=dict(loss=.5,grad_norm=1.)))
                if step%16==0:
                    loss=.1 if step==64 else .2+step/1000
                    history.append(dict(step=step,eval_loss=loss));progress.append(dict(step=step,logs=dict(eval_loss=loss)))
            (run/'progress.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in progress),encoding='utf-8');best=run/'checkpoints/checkpoint-64'
            removed={};inventories={}
            for step in (64,128):
                cp=run/f'checkpoints/checkpoint-{step}';cp.mkdir(parents=True);dump(cp/'trainer_state.json',dict(global_step=step,best_model_checkpoint=str(best),log_history=[r for r in history if r['step']<=step]));dump(cp/'adapter_config.json',{})
                hashes={p.name:sha(p) for p in cp.iterdir()}
                for name in a.BINARY_NAMES:
                    digest=hashlib.sha256(b'fixture adapter' if name=='adapter_model.safetensors' else b'fixture optimizer').hexdigest();hashes[name]=digest;removed[f'checkpoints/checkpoint-{step}/{name}']={'sha256':digest,'bytes':1}
                inventories[step]=dict(step=step,files_sha256=hashes);dump(cp/'personal_checkpoint_receipt.json',dict(checkpoint=inventories[step],inputs=snapshot))
            (run/'adapter').mkdir();adapter=run/'adapter/adapter_model.safetensors';adapter.write_bytes(b'fixture adapter')
            resource=dict(trainable_parameters=2,total_parameters=3,elapsed_seconds_this_session=1.,peak_allocated_bytes=4,peak_reserved_bytes=5,device='unit fixture; no GPU')
            summary=dict(status='completed_verified',inputs=snapshot,counts=dict(train=50,dev=100,test=400),completed_optimizer_steps=128,final_checkpoint=inventories[128],best_step=64,best_dev_loss=.1,best_checkpoint=str(best),adapter_sha256=sha(adapter),**resource);dump(run/'training_summary.json',summary)
            control=root/'control';label=a.sizes.condition_name(cfg);dump(control/'origins'/(label+'.json'),dict(config_sha256=sha(cfg_path),run_path=cfg['output_dir'],inputs_sha256='digest'))
            event=dict(status='completed',inputs_sha256='digest',worker_seconds=2.,metrics={k:resource[k] for k in ('elapsed_seconds_this_session','peak_allocated_bytes','peak_reserved_bytes')});session=control/'finished.json';dump(session,event);dump(run/'training_sessions.json',dict(files_sha256={session.relative_to(root).as_posix():sha(session)},sessions=[event]))
            eval_path=run/'evaluation/adapter.json';pred_path=eval_path.with_suffix('.predictions.jsonl');eval_path.parent.mkdir();predictions=[dict(id=r['id'],reference=r['messages'][-1]['content'],prediction=r['messages'][-1]['content']) for r in rows['test']];pred_path.write_text(''.join(json.dumps(p)+'\n' for p in predictions),encoding='utf-8')
            value=dict(status='complete_full400_scored',condition='adapter',quality=a.score_intents(rows['test'],predictions),resources={'seconds':1.});dump(eval_path,value);tool=root/'scripts/evaluate_research_samples.py';tool.parent.mkdir();tool.write_text('unit fixture',encoding='utf-8');dump(eval_path.with_suffix('.receipt.json'),dict(condition='adapter',inputs=snapshot,config='cfg.json',source_sha256=sha(data/'test.jsonl'),metrics_sha256=sha(eval_path),predictions_sha256=sha(pred_path),evaluator_sha256=sha(tool),adapter_sha256=sha(adapter)))
            cumulative=dict(worker_seconds_all_sessions=2.,trainer_window_seconds_all_sessions=1.,peak_allocated_bytes_all_sessions=4,peak_reserved_bytes_all_sessions=5,sessions=1)
            record=dict(status='research_training_and_full_test_audited',model_key=cfg['model_key'],seed=cfg['seed'],rank=16,alpha=32,quantization='none',recipe_id=cfg['recipe_id'],train_records=50,dev_records=100,test_records=400,optimizer_steps=128,dev_evaluations=8,best_step=64,best_dev_loss=.1,adapter_sha256=sha(adapter),training_summary_sha256=sha(run/'training_summary.json'),quality=value['quality'],generation_resources=value['resources'],training_resources=resource,cumulative_training_resources=cumulative)
            dump(run/'audit.json',record)
            verified,curve,diag=a.audit_run(reader,cfg,cfg_path,dict(original_audit=record,removed=removed),control,'digest')
            self.assertEqual(verified['quality']['macro_f1'],1.);self.assertEqual(len(curve),136);self.assertFalse(verified['cost_incomplete']);self.assertEqual(diag['reasons']['valid'],400)
            progress[0]['logs']['loss']=.8;(run/'progress.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in progress),encoding='utf-8')
            with self.assertRaises(ValueError):a.audit_run(a.Reader(root),cfg,cfg_path,dict(original_audit=record,removed=removed),control,'digest')
    def test_fixed_descriptive_contrasts_cover18_without_significance_claims(self):
        main=[];sample=[];baselines={}
        for model in a.sizes.spec()['models']:
            baselines[model]={'none_fewshot':{'quality':{'macro_f1':.8}}}
            for seed in a.sizes.spec()['training_seeds']:
                for mode in ('none','nf4','int8'):main.append(dict(model_key=model,seed=seed,quantization=mode,rank=16,alpha=32,quality={'macro_f1':.9}))
                for n in (50,100,200):sample.append(dict(model_key=model,seed=seed,train_size=n,quality={'macro_f1':.85}))
        rows=a.descriptive_comparisons(main,sample,baselines);self.assertEqual(len(rows),18)
        self.assertTrue(all('not test-resample CI' in r['interpretation'] for r in rows))
        self.assertAlmostEqual(next(r for r in rows if r['comparison']=='n50_minus_n500_bf16_r16_a32')['mean_difference_pp'],-5.)

    def test_export_updates_own_state_and_creates_valid_small_archive(self):
        import tarfile
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);dump(out/'execution_state.json',dict(stage='running_read_only_cpu_analysis'));(out/'report.md').write_text('unit aggregate only',encoding='utf-8')
            a.finish_export(out,dict(status='complete_read_only_cpu_analysis',scope='main'))
            self.assertEqual(a.load(out/'execution_state.json')['stage'],'complete_read_only_cpu_analysis')
            archive=out/'dayan-cloud-analysis.tar.gz'
            with tarfile.open(archive) as t:
                self.assertIn('audit.json',t.getnames());self.assertNotIn(archive.name,t.getnames())
            self.assertEqual((out/(archive.name+'.sha256')).read_text().split()[0],sha(archive))

    def test_curve_export_has_no_prompt_or_prediction(self):
        result=[];r=dict(condition='fixture',model_key='fixture',quantization='none',rank=16,alpha=32,train_size=50,seed=1)
        a.append_curves(result,r,[dict(step=1,logs=dict(loss=.2,grad_norm=.3,epoch=.1)),dict(step=1,logs=dict(train_runtime=1))])
        self.assertEqual(len(result),1);self.assertEqual(result[0]['grad_norm'],.3)
        self.assertNotIn('prediction',result[0]);self.assertNotIn('messages',result[0]);self.assertNotIn('id',result[0])

if __name__=='__main__':unittest.main()
