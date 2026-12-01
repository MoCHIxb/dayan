import ast
import builtins
from collections import Counter
from contextlib import nullcontext
import copy
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import symtable
import sys
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import research_data_resampling as d
import run_research_data_resampling as control
import train_research_resampling as trainer
import compact_research_resampling as compact
import prepare_lamp8b_followup as lamp

class ResamplingTests(unittest.TestCase):
    def real_rows(self):
        path=ROOT/'data/processed/banking77_v1/n500'
        if not path.exists():self.skipTest('Private real data are not in public checkout')
        return path,{s:d.read_rows(path/(s+'.jsonl')) for s in ('train','dev','test')}
    def test_fixed12_configurations_and48_stages(self):
        configs=list(d.configs());self.assertEqual(len(configs),12);self.assertEqual(len({d.condition_name(c) for c in configs}),12);self.assertEqual(len(control.stages()),48)
        for c in configs:
            self.assertEqual((c['model_key'],c['quantization'],c['lora_r'],c['lora_alpha'],c['max_steps'],c['eval_steps']),('qwen3_8b','none',16,32,128,16));self.assertNotIn('research_sample_size_v1',c['output_dir'])
    def test_wrong_seed_model_and_edited_config_rejected(self):
        with self.assertRaises(ValueError):d.canonical_config('phi4mini',50,20261113,20261203)
        with self.assertRaises(ValueError):d.canonical_config('qwen3_8b',50,20261123,20261203)
        c=next(d.configs());c['quantization']='nf4'
        with self.assertRaises(ValueError):trainer.validate_config(c)
    def test_frozen_predecessors_and_same_training_body(self):
        d.frozen_parents();old=(ROOT/'scripts/train_research_samples.py').read_text(encoding='utf-8');new=(ROOT/'scripts/train_research_resampling.py').read_text(encoding='utf-8')
        def body(text,name):return ast.dump(next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
        self.assertEqual(body(old.replace('research_sample_size_v1','research_data_resampling_v1'),'execute'),body(new,'execute'))
        old=(ROOT/'scripts/run_research_sample_size.py').read_text(encoding='utf-8')
        for a,b in [('research_sample_size_v1','research_data_resampling_v1'),('research_sample_size','research_data_resampling'),('train_research_samples','train_research_resampling'),('evaluate_research_samples','evaluate_research_resampling'),('audit_research_samples','audit_research_resampling'),('compact_research_samples','compact_research_resampling')]:old=old.replace(a,b)
        old=old.replace('new_trainings=45,reused_trainings=15','new_trainings=12,reused_trainings=0');self.assertEqual(body(old,'run'),body((ROOT/'scripts/run_research_data_resampling.py').read_text(encoding='utf-8'),'run'))
    def test_real_draws_are_balanced_nested_and_not_synthetic(self):
        path,rows=self.real_rows();original=copy.deepcopy(rows);draws=[]
        for seed in d.spec()['data_selection_seeds']:
            result=d.draw(rows['train'],seed);self.assertEqual(result,d.draw(rows['train'],seed));self.assertEqual(len(result),100)
            for n in (50,100):self.assertEqual(Counter(r['intent'] for r in result[:n]),Counter({lab:n//10 for lab in {r['intent'] for r in result}}))
            self.assertTrue(all(r in rows['train'] for r in result));draws.append(frozenset(r['id'] for r in result))
        self.assertEqual(len(set(draws)),3);self.assertEqual(original,rows)
    def test_real_data_build_and_byte_preserving_validation(self):
        path,rows=self.real_rows();spec=copy.deepcopy(d.spec());spec.update(source_data='source',derived_data='derived',output_root='outputs')
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);shutil.copytree(path,root/'source')
            with patch.object(d,'ROOT',root),patch.object(d,'spec',return_value=spec),patch.object(d,'source_rows',return_value=rows):
                counts=d.prepare_data();self.assertEqual(len(counts),6);d.verify_data();seed=spec['data_selection_seeds'][0];small=root/f'derived/d{seed}/n50';large=root/f'derived/d{seed}/n100'
                self.assertTrue((large/'train.jsonl').read_bytes().startswith((small/'train.jsonl').read_bytes()))
                for s in ('dev','test'):self.assertEqual((small/(s+'.jsonl')).read_bytes(),(path/(s+'.jsonl')).read_bytes())
                p=small/'train.jsonl';p.write_bytes(p.read_bytes()+b'\n')
                with self.assertRaises(ValueError):d.verify_data()
    def test_old_output_cannot_be_compacted(self):
        c=next(d.configs());c['output_dir']='experiments/research_sample_size_v1/runs/old/run'
        with self.assertRaises(ValueError):compact.safe_run(c)
    def test_global_references_in_new_scripts_are_bound(self):
        names=['research_data_resampling','run_research_data_resampling','train_research_resampling','evaluate_research_resampling','audit_research_resampling','compact_research_resampling','prepare_lamp8b_followup']
        for name in names:
            module=importlib.import_module(name);text=Path(module.__file__).read_text(encoding='utf-8');known=set(module.__dict__)|set(dir(builtins));table=symtable.symtable(text,module.__file__,'exec')
            def visit(t):
                for s in t.get_symbols():
                    if s.is_referenced() and s.is_global():self.assertIn(s.get_name(),known,(name,t.get_name(),s.get_name()))
                for child in t.get_children():visit(child)
            visit(table)
    def test_pause_without_training_and_disk_guard(self):
        with tempfile.TemporaryDirectory() as td,patch.object(control,'OUT',Path(td)),patch.object(control.parent,'lock',return_value=nullcontext()),patch.object(control,'check',return_value=({},{})),patch.object(control,'disk_guard'),patch.object(control,'stages',return_value=[dict(name='fixture',outputs=[])]),patch.object(control.subprocess,'run'):
            control.fresh(Path(td)/'pause.request',{});control.run();self.assertEqual(control.load(Path(td)/'execution_state.json')['stage'],'paused_between_stages')
        with patch.object(control.shutil,'disk_usage',return_value=type('D',(),{'free':1})()):
            with self.assertRaises(RuntimeError):control.disk_guard({'qwen3_8b':1})
    def test_plan_does_not_start_gpu(self):
        import os
        result=subprocess.run([sys.executable,str(ROOT/'scripts/run_research_data_resampling.py'),'plan'],capture_output=True,text=True,env=dict(os.environ,PYTHONPATH=str(ROOT/'src')+os.pathsep+str(ROOT/'scripts')))
        self.assertEqual(result.returncode,0,result.stderr);self.assertFalse(json.loads(result.stdout)['executable'])
    def test_hierarchical_report_six_cells_and_three_draws(self):
        configs=list(d.configs());mapping={str(d.config_path(c)):c for c in configs}
        def record(p):
            c=mapping[str(p)];v=.9+.001*d.spec()['data_selection_seeds'].index(c['data_selection_seed'])+.0001*d.spec()['training_seeds'].index(c['seed']);return dict(model_key='qwen3_8b',data_selection_seed=c['data_selection_seed'],seed=c['seed'],quality=dict(macro_f1=v,accuracy=v,minimum_class_recall=.7,invalid_rate=0.),cumulative_training_resources=dict(worker_seconds_all_sessions=1.,peak_allocated_bytes_all_sessions=2.))
        with tempfile.TemporaryDirectory() as td,patch.object(control,'OUT',Path(td)),patch.object(control,'verify_receipt'),patch.object(control,'load',return_value={}),patch.object(control,'audit_retained_or_live',side_effect=record):
            control.report({});r=json.loads((Path(td)/'results.json').read_text());self.assertEqual(len(r['runs']),12);self.assertEqual(len(r['cells']),6);self.assertEqual([x['data_draws'] for x in r['across_three_data_draws']],[3,3])

class LampTransferTests(unittest.TestCase):
    def test_real_private_pack_and_import_no_overwrite(self):
        source=ROOT/'data/processed/lamp7_bm25_k12'
        if not source.exists():self.skipTest('Owner private LaMP not published')
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);archive=root/'experiments/private_transfer/data.tar.gz';assets=lamp.ASSETS
            with patch.object(lamp,'ROOT',root),patch.object(lamp,'DATA',source),patch.object(lamp,'ASSETS',assets):lamp.pack(archive)
            with patch.object(lamp,'DATA',root/'imported'):
                lamp.import_data(archive);lamp.import_data(archive)
                for name in lamp.FILES:self.assertEqual((root/'imported'/name).read_bytes(),(source/name).read_bytes())
                p=root/'imported/dev.jsonl';p.write_bytes(b'preserve-different-file')
                with self.assertRaises(ValueError):lamp.import_data(archive)
                self.assertEqual(p.read_bytes(),b'preserve-different-file')
    def test_lamp_hash_manifest_and_complete_coverage(self):
        if not lamp.DATA.exists():self.skipTest('Owner private LaMP unavailable')
        data=lamp.verify_data();self.assertEqual(set(data),set(lamp.FILES));data['test.jsonl']+=b'\n'
        with self.assertRaises(ValueError):lamp.validate_payload(data)

if __name__=='__main__':unittest.main()
