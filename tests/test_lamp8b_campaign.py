import ast
from collections import Counter
from contextlib import nullcontext
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import symtable
import builtins
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import research_lamp8b as d
import train_lamp8b as train
import evaluate_lamp8b as ev
import audit_lamp8b as audit
import run_lamp8b_campaign as runner
import analyze_lamp8b_campaign as cpu

class LampCampaignTests(unittest.TestCase):
    def real(self,split='test'):
        p=ROOT/'data/processed/lamp7_bm25_k12'/('train_500.jsonl' if split=='train' else split+'.jsonl')
        if not p.exists():self.skipTest('Owner private real LaMP data not published')
        return d.read_rows(p)
    def test_twelve_configs_sixtyeight_gpu_and_fiftyfour_cpu_jobs(self):
        cs=list(d.configs());stages=runner.stages();jobs=cpu.jobs(Path('fixture-output'))
        self.assertEqual(len(cs),12);self.assertEqual(len({d.condition_name(c) for c in cs}),12);self.assertEqual(len(stages),68);self.assertEqual(len({s['name'] for s in stages}),68);self.assertEqual(Counter(s['kind'] for s in stages),Counter(train=12,generation=24,dev=12,audit=12,base=8));self.assertEqual(Counter(j['kind'] for j in jobs),Counter(bertscore=12,errors=12,copy=12,bootstrap=12,direct=6))
        for c in cs:self.assertEqual((c['train_size'],c['max_steps'],c['eval_steps'],c['max_length'],c['max_new_tokens'],c['lora_r'],c['lora_alpha']),(500,128,16,1536,128,16,32))
    def test_real_data_view_preserves_all_original_bytes(self):
        if not d.original.DATA.exists():self.skipTest('Private source absent')
        with tempfile.TemporaryDirectory() as td,patch.object(d,'DATA',Path(td)/'prepared'):
            rows=d.prepare_data();self.assertEqual({s:len(v) for s,v in rows.items()},dict(train=500,dev=1500,test=1496))
            for target,source in [('train','train_500'),('dev','dev'),('test','test')]:self.assertEqual((d.DATA/(target+'.jsonl')).read_bytes(),(d.original.DATA/(source+'.jsonl')).read_bytes())
            p=d.DATA/'test.jsonl';p.write_bytes(p.read_bytes()+b'\n')
            with self.assertRaises(ValueError):d.verify_prepared(d.DATA)
    def test_profile_removal_is_original_algorithm_and_preserves_target(self):
        old=(ROOT/'scripts/evaluate_generation.py').read_text(encoding='utf-8');new=Path(d.__file__).read_text(encoding='utf-8')
        def fn(s,n):return ast.dump(next(x for x in ast.parse(s).body if isinstance(x,ast.FunctionDef) and x.name==n))
        self.assertEqual(fn(old,'without_profile'),fn(new,'without_profile'));self.assertEqual(fn(old,'style_features'),fn(new,'style_features'))
        row=self.real()[0];original=copy.deepcopy(row);v=ev.render_row(row,'no_profile');self.assertEqual(v['messages'][-1],row['messages'][-1]);self.assertEqual(v['id'],row['id']);self.assertEqual(row,original)
    def test_original_corpus_metrics_and_styles_on_real_references(self):
        rows=self.real()[:3];pred=[dict(id=r['id'],reference=r['messages'][-1]['content'],prediction=r['messages'][-1]['content']) for r in rows];q=d.quality(pred);self.assertAlmostEqual(q['bleu'],100);self.assertAlmostEqual(q['chrf'],100);self.assertEqual(q['exact_match'],1);self.assertTrue(all(v==0 for v in q['style_feature_mae'].values()))
    def test_native_trainer_body_is_unchanged_except_scope_and_description(self):
        d.frozen_parents();old=(ROOT/'scripts/train_research_resampling.py').read_text(encoding='utf-8').replace('research_data_resampling_v1','lamp8b_campaign_v1').replace('Fixed-budget five-seed sample-size classification training; full held-out generation/scoring audited separately; not style/forgetting proof','Three-seed native LaMP500 training; full held-out generation/semantic statistics audited separately; shared adapter not per-user model or forgetting proof');new=Path(train.__file__).read_text(encoding='utf-8')
        def fn(s):return ast.dump(next(x for x in ast.parse(s).body if isinstance(x,ast.FunctionDef) and x.name=='execute'))
        self.assertEqual(fn(old),fn(new))
    def test_wrong_model_or_budget_rejected(self):
        with self.assertRaises(ValueError):d.canonical_config('phi4mini','none',20261113)
        with self.assertRaises(ValueError):d.canonical_config('qwen3_8b','int8',20261113)
        c=next(d.configs());c['max_length']=768
        with self.assertRaises(ValueError):train.validate_config(c)
    def test_full_original_prediction_identity_required(self):
        rows=self.real();pred=[dict(id=r['id'],reference=r['messages'][-1]['content'],prediction='') for r in rows];d.prediction_rows(rows,pred)
        with self.assertRaises(ValueError):d.prediction_rows(rows,pred[:-1])
        bad=copy.deepcopy(pred);bad[0]['reference']='altered interface fixture'
        with self.assertRaises(ValueError):d.prediction_rows(rows,bad)
    def test_generation_receipt_recomputes_all1496_and_rejects_missing_row(self):
        rows=self.real();pred=[dict(id=r['id'],reference=r['messages'][-1]['content'],prediction=r['messages'][-1]['content'],generated_tokens=1,reached_max_new_tokens=False) for r in rows]
        with tempfile.TemporaryDirectory() as td,patch.object(audit,'ROOT',Path(td)),patch.object(audit,'validate_config',return_value={}):
            root=Path(td);d.fresh(root/'config.json',dict(data_dir='data',output_dir='run'));(root/'data').mkdir();(root/'scripts').mkdir();(root/'scripts/evaluate_lamp8b.py').write_bytes((ROOT/'scripts/evaluate_lamp8b.py').read_bytes());(root/'data/test.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8');out=root/'base.json';pf=out.with_suffix('.predictions.jsonl');pf.write_text(''.join(json.dumps(r)+'\n' for r in pred),encoding='utf-8');d.fresh(out,dict(status='complete_full1496_native_generation',condition='base_profile',quality=d.quality(pred),hit_generation_limit_count=0,resources=dict(elapsed_seconds=1.)))
            receipt=dict(config=str(root/'config.json'),condition='base_profile',inputs={'fixture':True},source_sha256=d.sha(root/'data/test.jsonl'),adapter_sha256=None,rows_sha256=d.sha(pf),metrics_sha256=d.sha(out),evaluator_sha256=d.sha(root/'scripts/evaluate_lamp8b.py'));d.fresh(out.with_suffix('.receipt.json'),receipt);audit.audit_evaluation(root/'config.json','base','profile',out,{'fixture':True})
            pf.write_text(''.join(json.dumps(r)+'\n' for r in pred[:-1]),encoding='utf-8');receipt['rows_sha256']=d.sha(pf);out.with_suffix('.receipt.json').write_text(json.dumps(receipt),encoding='utf-8')
            with self.assertRaises(ValueError):audit.audit_evaluation(root/'config.json','base','profile',out,{'fixture':True})
    def test_full_selected1500_dev_token_weighting_and_invalid_tokens(self):
        rows=self.real('dev')
        with tempfile.TemporaryDirectory() as td,patch.object(audit,'ROOT',Path(td)),patch.object(audit,'validate_config',return_value={}):
            root=Path(td);d.fresh(root/'config.json',dict(data_dir='data',output_dir='run'));(root/'data').mkdir();(root/'scripts').mkdir();(root/'scripts/evaluate_lamp8b.py').write_bytes((ROOT/'scripts/evaluate_lamp8b.py').read_bytes());(root/'data/dev.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8');(root/'run/adapter').mkdir(parents=True);(root/'run/adapter/adapter_model.safetensors').write_bytes(b'numeric metadata fixture only, never loaded')
            items=[dict(id=r['id'],loss=.5,supervised_tokens=2) for r in rows];out=root/'dev.json';pf=out.with_suffix('.per_item.jsonl');pf.write_text(''.join(json.dumps(r)+'\n' for r in items),encoding='utf-8');d.fresh(out,dict(status='complete_full1500_native_dev',condition='selected_dev',samples=1500,mean_record_loss=.5,token_weighted_nll=.5,token_weighted_perplexity=math.exp(.5),perplexity_status='finite',supervised_tokens=3000,resources=dict(elapsed_seconds=1.)))
            receipt=dict(config=str(root/'config.json'),condition='selected_dev',inputs={'fixture':True},source_sha256=d.sha(root/'data/dev.jsonl'),adapter_sha256=d.sha(root/'run/adapter/adapter_model.safetensors'),rows_sha256=d.sha(pf),metrics_sha256=d.sha(out),evaluator_sha256=d.sha(root/'scripts/evaluate_lamp8b.py'));d.fresh(out.with_suffix('.receipt.json'),receipt);audit.audit_evaluation(root/'config.json','dev','profile',out,{'fixture':True})
            items[0]['supervised_tokens']=0;pf.write_text(''.join(json.dumps(r)+'\n' for r in items),encoding='utf-8');receipt['rows_sha256']=d.sha(pf);out.with_suffix('.receipt.json').write_text(json.dumps(receipt),encoding='utf-8')
            with self.assertRaises(ValueError):audit.audit_evaluation(root/'config.json','dev','profile',out,{'fixture':True})
    def test_gpu_pause_stops_between_stages_without_model(self):
        with tempfile.TemporaryDirectory() as td,patch.object(runner,'OUT',Path(td)),patch.object(runner.parent,'lock',return_value=nullcontext()),patch.object(runner,'check',return_value=({},{})),patch.object(runner,'disk_guard'),patch.object(runner,'stages',return_value=[dict(name='fixture',outputs=[])]),patch.object(runner.subprocess,'run'):
            d.fresh(Path(td)/'pause.request',{});runner.run();self.assertEqual(d.load(Path(td)/'execution_state.json')['stage'],'paused_between_stages')
    def test_disk_guard_does_not_delete_on_low_space(self):
        with patch.object(runner.shutil,'disk_usage',return_value=type('D',(),{'free':1})()):
            with self.assertRaises(RuntimeError):runner.disk_guard({'qwen3_8b':1,'mistral7b':1})
    def test_cpu_rejects_short_or_wrong_bootstrap_and_bert_recipe(self):
        for job,value in [(dict(kind='bootstrap'),dict(samples=1496,bootstrap_resamples=100,seed=20251206)),(dict(kind='bertscore'),dict(samples=1496,idf=False,rescale_with_baseline=True,model='roberta-large'))]:
            with self.assertRaises(ValueError):cpu.validate_job(job,value)
        cpu.validate_job(dict(kind='bootstrap'),dict(samples=1496,bootstrap_resamples=2000,seed=20251206))
    def test_cpu_archive_checksum_and_path_protection(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'bad.tar.gz'
            with tarfile.open(p,'w:gz') as t:
                i=tarfile.TarInfo('../bad.json');b=b'{}';i.size=len(b);t.addfile(i,io.BytesIO(b))
            p.with_name(p.name+'.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest()+'  bad.tar.gz')
            with self.assertRaises(ValueError):cpu.unpack(p,Path(td)/'output')
    def test_three_seed_statistics_not_pooled(self):
        self.assertAlmostEqual(d.summary([1.,2.,3.])['sample_sd'],1)
        with self.assertRaises(ValueError):d.summary([1.,2.])
    def test_plan_all_entries_are_non_executing(self):
        for file,args in [('run_lamp8b_campaign.py',['plan']),('analyze_lamp8b_campaign.py',['plan']),('evaluate_lamp8b.py',['--config','fixture.json','--action','base','--output','fixture.json'])]:
            p=subprocess.run([sys.executable,str(ROOT/'scripts'/file),*args],capture_output=True,text=True,env=dict(os.environ,PYTHONPATH=str(ROOT/'src')+os.pathsep+str(ROOT/'scripts')));self.assertEqual(p.returncode,0,p.stderr);self.assertFalse(json.loads(p.stdout)['executable'])
    def test_global_references_in_all_new_functions_are_bound(self):
        for module in (d,train,ev,audit,runner,cpu):
            table=symtable.symtable(Path(module.__file__).read_text(encoding='utf-8'),module.__file__,'exec');known=set(module.__dict__)|set(dir(builtins))
            def visit(t):
                for s in t.get_symbols():
                    if s.is_referenced() and s.is_global():self.assertIn(s.get_name(),known,(module.__name__,t.get_name(),s.get_name()))
                for child in t.get_children():visit(child)
            visit(table)

if __name__=='__main__':unittest.main()
