"""CPU-only fixtures, never real/model training, for sample-size campaign contracts."""
import ast
import builtins
from contextlib import nullcontext
import importlib
import json
from pathlib import Path
import symtable
import sys
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import research_sample_size as design
import run_research_sample_size as runner
import train_research_samples as train
import compact_research_samples as compact
import research_grid

class SampleSizeTests(unittest.TestCase):
    def test_45_new_conditions_and_original_recipe_parity(self):
        configs=list(design.configs());self.assertEqual(len(configs),45);self.assertEqual(len({design.condition_name(c) for c in configs}),45)
        for c in configs:
            original=research_grid.config(c['model_key'],'none',16,32,c['seed'])
            for key in original:
                if key not in ('protocol_id','output_dir','data_dir'):self.assertEqual(c[key],original[key])
            self.assertIn(c['train_size'],[50,100,200]);self.assertTrue(c['output_dir'].startswith('experiments/research_sample_size_v1/runs/'))
        with self.assertRaises(ValueError):design.canonical_config('qwen3_8b',500,20261113)
        with self.assertRaises(ValueError):design.canonical_config('qwen3_8b',100,0)
        design.frozen_parents()

    def test_all_180_stage_commands_and_globals_bound(self):
        stages=runner.stages();self.assertEqual(len(stages),180);self.assertEqual(len({s['name'] for s in stages}),180)
        self.assertEqual([s['kind'] for s in stages[:4]],['train','test','audit','retain'])
        for stage in stages:
            self.assertNotIn('research_banking_v2/',stage['config'])
            self.assertTrue(all('research_sample_size_v1/' in p.replace('\\','/') for p in stage['outputs']))
        for name in ('research_sample_size','run_research_sample_size','train_research_samples','evaluate_research_samples','audit_research_samples','compact_research_samples'):
            module=importlib.import_module(name);tree=symtable.symtable(Path(module.__file__).read_text(encoding='utf-8-sig'),module.__file__,'exec');bound=set(vars(module))|set(vars(builtins))
            def check(scope):
                for symbol in scope.get_symbols():
                    if symbol.is_referenced() and symbol.is_global():self.assertIn(symbol.get_name(),bound,(name,symbol.get_name()))
                for child in scope.get_children():check(child)
            for child in tree.get_children():check(child)

    def test_training_algorithm_matches_frozen_parent(self):
        def body(path):
            tree=ast.parse(path.read_text(encoding='utf-8-sig'));return next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='execute')
        old=body(ROOT/'scripts/train_research_grid.py');new=body(ROOT/'scripts/train_research_samples.py')
        class Normalize(ast.NodeTransformer):
            def visit_Constant(self,node):
                if isinstance(node.value,str):
                    node.value=node.value.replace('research_sample_size_v1','research_banking_v2').replace('Fixed-budget five-seed sample-size classification training;','Formal five-seed full-factorial classification training;')
                return node
            def visit_Call(self,node):
                self.generic_visit(node);node.keywords=[k for k in node.keywords if k.arg!='completed_epochs'];return node
        self.assertEqual(ast.dump(old),ast.dump(Normalize().visit(new)))

    def test_nested_data_exact_bytes_manifest_and_tamper_rejection(self):
        # Synthetic unit-test fixtures only; never saved in formal data or model inputs.
        with tempfile.TemporaryDirectory() as td,patch.object(design,'ROOT',Path(td)):
            root=Path(td);d=json.loads((ROOT/'configs/research_sample_size_v1/protocol.json').read_text())
            source=root/d['source_data'];source.mkdir(parents=True)
            rows={split:[dict(id=f'fixture-{split}-{i}',intent=f'label{i%10}',source_group=f'fixture-{split}-{i}') for i in range(n)] for split,n in [('train',500),('dev',100),('test',400)]}
            for split,records in rows.items():(source/(split+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf-8')
            (source/'manifest.json').write_text(json.dumps(dict(schema_version=1,purpose='personal_adapter_example_v1')),encoding='utf-8')
            def fake_verify(path):
                path=Path(path);m=design.load(path/'manifest.json');actual={s:design.read_rows(path/(s+'.jsonl')) for s in rows}
                for filename,expected in m.get('files_sha256',{}).items():
                    if design.sha(path/filename)!=expected:raise ValueError('fixture hash changed')
                return actual
            with patch.object(design,'spec',return_value=d),patch.object(design,'source_rows',return_value=rows),patch.object(design,'verify_prepared',side_effect=fake_verify),patch.object(design,'verify_automated_audit',return_value={'fixture':'passed'}):
                counts=design.prepare_data();self.assertEqual(counts['100'],dict(train=100,dev=100,test=400));self.assertEqual(counts,design.prepare_data())
                target=root/d['derived_data']/'n100';self.assertEqual(design.read_rows(target/'train.jsonl'),rows['train'][:100])
                original=(target/'test.jsonl').read_bytes();(target/'test.jsonl').write_bytes(original+b'\n')
                with self.assertRaises(ValueError):design.verify_data()
                self.assertEqual((source/'test.jsonl').read_bytes(),original)

    def test_real_validator_strips_metadata_but_preparation_keeps_original_bytes(self):
        # Isolated synthetic schema fixtures, never formal data or model training.
        import hashlib
        from personal_llm_data.personal_data import verify_prepared
        from personal_llm_data.banking77 import LABELS
        d=design.spec()
        with tempfile.TemporaryDirectory() as td,patch.object(design,'ROOT',Path(td)),patch.object(design,'spec',return_value=d):
            root=Path(td);source=root/d['source_data'];source.mkdir(parents=True)
            for split,n in [('train',500),('dev',100),('test',400)]:
                rows=[]
                for i in range(n):
                    token=hashlib.sha256(f'unit-fixture/{split}/{i}'.encode()).hexdigest();label=LABELS[i%10]
                    rows.append(dict(id=f'fixture-{split}-{i}',source_group=token,intent=label,provenance={'test_fixture_only':True},messages=[dict(role='user',content=json.dumps({'user_request':'unit fixture '+token})),dict(role='assistant',content=json.dumps({'label':label}))]))
                (source/(split+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
            hashes={split+'.jsonl':design.sha(source/(split+'.jsonl')) for split in ('train','dev','test')}
            design.fresh(source/'manifest.json',dict(schema_version=1,purpose='personal_adapter_example_v1',counts=dict(train=500,dev=100,test=400),files_sha256=hashes,real_authorization_declared=True,manual_near_duplicate_review_declared=True))
            design.fresh(root/'repro/banking77_assets.json',dict(data_sha256={'n500/'+k:v for k,v in hashes.items()}))
            normalized=verify_prepared(source);self.assertNotIn('intent',normalized['train'][0]);self.assertNotIn('provenance',normalized['train'][0])
            raw=design.source_rows();self.assertIn('intent',raw['train'][0]);self.assertIn('provenance',raw['train'][0])
            counts=design.prepare_data();self.assertEqual(counts['100'],dict(train=100,dev=100,test=400))
            self.assertEqual(design.verify_data(),counts)
            for size in (50,100,200):
                target=root/d['derived_data']/f'n{size}'
                self.assertNotIn('intent',verify_prepared(target)['train'][0])
                self.assertEqual((target/'train.jsonl').read_bytes(),b''.join((source/'train.jsonl').read_bytes().splitlines(keepends=True)[:size]))
            (root/d['derived_data']/'n100/test.jsonl').write_bytes((source/'test.jsonl').read_bytes()+b'\n')
            with self.assertRaises(ValueError):design.verify_data()

    def test_variable_count_validator_rejects_wrong_count_or_recipe(self):
        c=design.canonical_config('qwen3_8b',100,20261113)
        with tempfile.TemporaryDirectory() as td,patch.object(train,'ROOT',Path(td)):
            path=Path(td)/c['model_name_or_path'];path.mkdir(parents=True);(path/'config.json').write_text('{"model_type":"qwen3"}')
            with patch.object(train,'verify_prepared',return_value=dict(train=[{}]*100,dev=[{}]*100,test=[{}]*400)):
                self.assertEqual(len(train.validate_config(c)['train']),100)
                with self.assertRaises(ValueError):train.validate_config(dict(c,lora_r=8))
            with patch.object(train,'verify_prepared',return_value=dict(train=[{}]*50,dev=[{}]*100,test=[{}]*400)):
                with self.assertRaises(ValueError):train.validate_config(c)

    def test_retention_rejects_old_path_and_deletion_outside_whitelist(self):
        c=design.canonical_config('qwen3_8b',100,20261113)
        with tempfile.TemporaryDirectory() as td,patch.object(compact,'ROOT',Path(td)),patch.object(compact,'CONTROL',Path(td)/'experiments/research_sample_size_v1'):
            run=compact.safe_run(c);run.mkdir(parents=True)
            self.assertEqual(compact.candidate(run,'checkpoints/checkpoint-128/optimizer.pt',True),run/'checkpoints/checkpoint-128/optimizer.pt')
            for path in ('../old/optimizer.pt','training_summary.json','checkpoints/checkpoint-128/trainer_state.json','adapter/adapter_model.safetensors'):
                with self.assertRaises(ValueError):compact.candidate(run,path,True)
            with self.assertRaises(ValueError):compact.safe_run(dict(c,output_dir='experiments/research_banking_v2/old/run'))

    def test_reuse15_requires_original_receipts_and_exact_summary_rows(self):
        import run_reduced_backbones as reduced
        import compact_research_grid as original_compact
        conditions=reduced.subset_conditions('all')
        records=[dict(model_key=c['model_key'],quantization=c['quantization'],rank=c['lora_r'],alpha=c['lora_alpha'],seed=c['seed']) for c in conditions]
        index={str(research_grid.config_path(c)):r for c,r in zip(conditions,records)}
        stages=[]
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);(out/'scope_reduction_v1').mkdir()
            data=out/design.spec()['source_data'];data.mkdir(parents=True)
            for split in ('dev','test'):(data/(split+'.jsonl')).write_text('fixture only',encoding='utf-8')
            summary=dict(status='complete_reduced_scope_analysis_evidence_verified',audited_trainings=445,runs=records,baselines={})
            runner.fresh(out/'scope_reduction_v1/all_results.json',summary)
            runner.fresh(out/'scope_reduction_v1/execution_state.json',dict(status=summary['status'],scope='all',audited_trainings=445,target_trainings=445))
            for c in conditions:
                if c['quantization']=='none' and c['lora_r']==16 and c['lora_alpha']==32:
                    for suffix in ('train','test','audit','retain'):
                        stage=dict(name=runner.parent.name(c)+'_'+suffix);stages.append(stage);runner.fresh(out/'receipts'/(stage['name']+'.json'),{})
            summary['baselines']={m:{'none_zero':{'fixture':'zero'},'none_fewshot':{'fixture':'fewshot'}} for m in design.spec()['models']}
            runner.write_json(out/'scope_reduction_v1/all_results.json',summary)
            for model in design.spec()['models']:
                for variant in ('zero','fewshot'):
                    stage=dict(name=f'baseline_{model}_none_{variant}',config='fixture.json');stages.append(stage);runner.fresh(out/'receipts'/(stage['name']+'.json'),{})
            current={'fixture':1};runner.fresh(out/'manifest.json',dict(inputs=current,inputs_sha256=runner.digest(current),stages=stages))
            with patch.object(runner,'ROOT',out),patch.object(runner.parent,'OUT',out),patch.object(runner.parent,'inputs',return_value=current),patch.object(runner.parent,'stages',return_value=stages),patch.object(runner.parent,'verify_receipt') as verify,patch.object(runner.parent,'audit_evaluation',side_effect=lambda cfg,variant,path:{'fixture':variant}),patch.object(original_compact,'audit_retained_or_live',side_effect=lambda cfg:index[str(cfg)]) as audit,patch.object(design,'source_rows'):
                reuse=runner.verify_parent_reuse();self.assertEqual(len(reuse['records']),15);self.assertEqual(audit.call_count,15);self.assertEqual(verify.call_count,66)
                # A changed aggregate cannot be accepted just because completion status says complete.
                records[0]['untrusted_change']=True
                summary['runs'][0]['untrusted_change']=True
                runner.write_json(out/'scope_reduction_v1/all_results.json',summary)
                with patch.object(original_compact,'audit_retained_or_live',side_effect=lambda cfg:dict(index[str(cfg)],unexpected=True)):
                    with self.assertRaises(ValueError):runner.verify_parent_reuse()

    def test_final_report_contains60_unique_results_and12_five_seed_cells(self):
        configs=list(design.configs());mapping={str(design.config_path(c)):c for c in configs}
        def record(c,size):
            return dict(model_key=c['model_key'],seed=c['seed'],train_records=size,best_dev_loss=.02,quality=dict(macro_f1=.9+size/10000,accuracy=.95,minimum_class_recall=.8,invalid_rate=0.),cumulative_training_resources=dict(worker_seconds_all_sessions=1.,peak_allocated_bytes_all_sessions=100))
        reuse=[dict(record(research_grid.config(m,'none',16,32,seed),500),train_size=500,reused_from='fixture') for m in design.spec()['models'] for seed in design.spec()['training_seeds']]
        current={'fixture':1}
        with tempfile.TemporaryDirectory() as td,patch.object(runner,'OUT',Path(td)),patch.object(runner,'stages',return_value=[]),patch.object(runner,'verify_parent_reuse',return_value=dict(records=reuse,baselines={})),patch.object(runner,'audit_retained_or_live',side_effect=lambda cfg:record(mapping[str(cfg)],mapping[str(cfg)]['train_size'])):
            runner.fresh(Path(td)/'manifest.json',dict(inputs=current,inputs_sha256=runner.digest(current),stages=[]))
            runner.report(current);result=runner.load(Path(td)/'results.json');self.assertEqual(len(result['runs']),60);self.assertEqual(len(result['cells']),12)
            self.assertEqual(result['status'],'complete_sample_size60_audited')
            self.assertEqual([c['paired_seed_macro_f1_difference_vs_n500']['mean'] for c in result['cells'] if c['train_size']==500],[0.,0.,0.])
            runner.report(current)  # Same verified final result is idempotent, not overwritten differently.

    def test_pause_then_resume_and_receipt_skip_with_mock_workers(self):
        self._run_fixture(fail=False)
    def test_failed_attempt_is_preserved_without_automatic_retry(self):
        self._run_fixture(fail=True)
    def _run_fixture(self,fail):
        c=design.canonical_config('qwen3_8b',100,20261113);relative=design.config_path(c)
        stage=dict(name=design.condition_name(c)+'_train',kind='train',config=str(relative),command=['python','fixture-only'],outputs=[c['output_dir']+'/training_summary.json'])
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=root/'control';run=root/c['output_dir'];config_path=root/relative;config_path.parent.mkdir(parents=True);config_path.write_text(json.dumps(c));launches=[]
            def worker(command,**kwargs):
                if command[-1]=='check':return
                launches.append(command)
                if fail:raise RuntimeError('fixture failure')
                checkpoint=run/'checkpoints/checkpoint-16';checkpoint.mkdir(parents=True,exist_ok=True)
                metrics=dict(elapsed_seconds_this_session=1.,peak_allocated_bytes=100,peak_reserved_bytes=200)
                if len(launches)==1:
                    runner.write_json(run/'run_status.json',dict(stage='paused_checkpoint_verified',checkpoint=str(checkpoint),evidence=dict(step=16)));runner.write_json(run/'pause_metrics.16.json',metrics)
                else:
                    self.assertEqual(command[-2:],['--resume-from-checkpoint',str(checkpoint.resolve())]);runner.write_json(run/'run_status.json',dict(stage='completed_verified'));runner.write_json(run/'training_summary.json',metrics)
            with patch.object(runner,'ROOT',root),patch.object(runner,'OUT',out),patch.object(runner.parent,'lock',return_value=nullcontext()),patch.object(runner,'check',return_value=({'fixture':1},{})),patch.object(runner,'inputs',return_value={'fixture':1}),patch.object(runner,'stages',return_value=[stage]),patch.object(runner,'disk_guard'),patch.object(runner,'verify_checkpoint'),patch.object(runner,'inputs_snapshot',return_value={}),patch.object(runner,'report') as report,patch.object(runner.subprocess,'run',side_effect=worker):
                if fail:
                    with self.assertRaises(RuntimeError):runner.run()
                    self.assertEqual(runner.load(out/'execution_state.json')['stage'],'failed')
                    with self.assertRaises(ValueError):runner.run(resume=True)
                    self.assertEqual(len(launches),1)
                else:
                    runner.run();self.assertEqual(runner.load(out/'execution_state.json')['stage'],'paused_checkpoint_verified')
                    runner.run(resume=True);self.assertEqual([r['status'] for r in runner.load(run/'training_sessions.json')['sessions']],['paused','completed']);self.assertTrue((out/'receipts'/(stage['name']+'.json')).exists())
                    runner.run(resume=True);self.assertEqual(len(launches),2);report.assert_called()

if __name__=='__main__':unittest.main()
