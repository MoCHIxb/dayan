import ast
import builtins
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import symtable
import sys
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import gpu_probe_lamp8b as probe

def dump(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v),encoding='utf-8')

class LampProbeTests(unittest.TestCase):
    def native(self):return json.loads((ROOT/'results/lamp8b_native_budget.json').read_text(encoding='utf-8'))
    def test_complete_native_inventory_meets_fixed_budget(self):
        report=self.native();probe.validate_native(report,probe.load(probe.SPEC));self.assertEqual(probe.sha(ROOT/'results/lamp8b_native_budget.json'),probe.load(probe.SPEC)['native_budget_sha256'])
        self.assertEqual(sum(s['checked'] for m in report['models'].values() for s in m['splits'].values()),6992)
    def test_partial_or_overlong_native_inventory_rejected(self):
        for field,value in [('checked',1495),('max_prompt',1500),('max_target',129)]:
            r=self.native();r['models']['qwen3_8b']['splits']['test'][field]=value
            with self.assertRaises(ValueError):probe.validate_native(r,probe.load(probe.SPEC))
        r=self.native();r['models']['mistral7b']['issues']=[{'error':'fixture'}]
        with self.assertRaises(ValueError):probe.validate_native(r,probe.load(probe.SPEC))
    def test_plan_and_missing_execute_do_not_start_model(self):
        for args in (['plan'],['run'],['worker','--model','qwen3_8b','--mode','none','--phase','train']):
            p=subprocess.run([sys.executable,str(ROOT/'scripts/gpu_probe_lamp8b.py'),*args],capture_output=True,text=True,env=dict(os.environ,PYTHONPATH=str(ROOT/'src')+os.pathsep+str(ROOT/'scripts')));self.assertEqual(p.returncode,0,p.stderr);self.assertFalse(json.loads(p.stdout)['executable'])
    def test_longest_real_training_rows_are_selected_with_id_ties(self):
        path=ROOT/'data/processed/lamp7_bm25_k12/train_500.jsonl'
        if not path.exists():self.skipTest('Private LaMP not published')
        rows=probe.read_rows(path);index={r['id']:i for i,r in enumerate(rows)}
        def numeric_encoding(tok,row,key):
            # Numeric interface fixtures only; not tokenized/model/training examples.
            i=index[row['id']];n,p=(589,546) if i==0 else (589,543) if i==1 else (500,453) if i==2 else (100,60)
            return [0]*n,[-100]*p+[0]*(n-p),[0]*p
        with patch.object(probe,'read_rows',return_value=rows),patch.object(probe,'supervised_ids',side_effect=numeric_encoding),patch.object(probe,'load',return_value=self.native()):
            selected=probe.selected_rows(object(),'qwen3_8b');self.assertEqual([r['id'] for r in selected],sorted([rows[0]['id'],rows[1]['id']],key=str))
    def test_native_encoder_uses_untruncated1536_and128(self):
        value=({'input_ids':[1,2],'labels':[-100,2]},[1]);tok=object();row={'fixture':'encoding interface only'}
        with patch.object(probe,'encode_row',return_value=value) as encode:
            self.assertEqual(probe.supervised_ids(tok,row,'qwen3_8b'),([1,2],[-100,2],[1]));encode.assert_called_once_with(tok,row,'qwen3_8b',1536,128)
    def fixture(self,root):
        # Temporary receipt/state bytes only; never used to load or train a model.
        d=root/'qwen3_8b_none';files=['adapter/adapter_model.safetensors','adapter/adapter_config.json','optimizer.pt','scheduler.pt','rng.pt','python_numpy_rng.json','trainer_state.json']
        for name in files:
            p=d/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'fixture-state')
        dump(d/'trainer_state.json',dict(global_step=1));dump(d/'adapter/adapter_config.json',dict(r=16,lora_alpha=32,task_type='CAUSAL_LM',target_modules=probe.catalog()['models']['qwen3_8b']['lora_projections']))
        dump(d/'generation_probe.json',dict(diagnostic_only=True,not_test_score=True,source_scope='real_train_only',max_new_tokens=128,generated_tokens=1))
        dump(d/'train_receipt.json',dict(status='probe_step1_saved',files_sha256={f:probe.sha(d/f) for f in files},native_train_lengths=[589,588],losses=[1.,2.],peak_allocated_bytes=100,peak_reserved_bytes=200));dump(d/'restore_receipt.json',dict(status='probe_restored_step2_and_generation_completed',generation_sha256=probe.sha(d/'generation_probe.json'),losses=[.5,.6],peak_allocated_bytes=120,peak_reserved_bytes=240))
        dump(d/'complete.json',dict(status='lamp_diagnostic_pair_completed',inputs={'fixture':1},train_receipt_sha256=probe.sha(d/'train_receipt.json'),restore_receipt_sha256=probe.sha(d/'restore_receipt.json')));return d
    def test_receipt_integrity_and_mandatory_full_state(self):
        with tempfile.TemporaryDirectory() as td,patch.object(probe,'BASE',Path(td)):
            d=self.fixture(Path(td));self.assertEqual(probe.verify_condition('qwen3_8b','none',{'fixture':1})['model'],'qwen3_8b');(d/'optimizer.pt').write_bytes(b'tampered')
            with self.assertRaises(ValueError):probe.verify_condition('qwen3_8b','none',{'fixture':1})
        with tempfile.TemporaryDirectory() as td,patch.object(probe,'BASE',Path(td)):
            d=self.fixture(Path(td));r=probe.load(d/'train_receipt.json');del r['files_sha256']['rng.pt'];dump(d/'train_receipt.json',r);c=probe.load(d/'complete.json');c['train_receipt_sha256']=probe.sha(d/'train_receipt.json');dump(d/'complete.json',c)
            with self.assertRaises(ValueError):probe.verify_condition('qwen3_8b','none',{'fixture':1})
    def test_probe_worker_algorithm_is_versioned_from_predecessor(self):
        old=(ROOT/'scripts/gpu_probe_research.py').read_text(encoding='utf-8');s=ast.get_source_segment(old,next(n for n in ast.parse(old).body if isinstance(n,ast.FunctionDef) and n.name=='worker'));s=s.replace('rows=read_rows(DATA)[:2]','rows=selected_rows(tokenizer,key)').replace('r=8,lora_alpha=16','r=16,lora_alpha=32').replace('set_seed(20261116)','set_seed(20261201)').replace('max_new_tokens=64','max_new_tokens=128');s=s.replace('pad_token_id=tokenizer.eos_token_id)','pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)');s=s.replace("not_test_score=True))","not_test_score=True,generated_tokens=int(generation.shape[1]-len(prompt)),max_new_tokens=128,source_scope='real_train_only'))");s=s.replace('trainable_parameters=sum(p.numel() for p in params),',"trainable_parameters=sum(p.numel() for p in params),native_train_lengths=[len(e[0]) for e in encodings],selection='two_longest_native_train_sequences_tie_id',");s=s.replace('model.eval();prompt=encodings[0][2];generation=','model.eval();model.config.use_cache=True;prompt=encodings[0][2];generation=')
        new=next(n for n in ast.parse(Path(probe.__file__).read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef) and n.name=='worker');self.assertEqual(ast.dump(ast.parse(s).body[0]),ast.dump(new))
    def test_all_global_references_bound(self):
        table=symtable.symtable(Path(probe.__file__).read_text(encoding='utf-8'),probe.__file__,'exec');known=set(probe.__dict__)|set(dir(builtins))
        def visit(t):
            for s in t.get_symbols():
                if s.is_referenced() and s.is_global():self.assertIn(s.get_name(),known)
            for child in t.get_children():visit(child)
        visit(table)

if __name__=='__main__':unittest.main()
