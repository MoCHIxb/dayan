import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import run_research_followup as cloud
import analyze_followup_statistics as local
from personal_llm_data.banking77 import LABELS

class FollowupTests(unittest.TestCase):
    def test_finite_plan_and_worker_require_explicit_opt_in(self):
        for args in (['plan'],['worker','--model','qwen3_8b','--demo','1']):
            p=subprocess.run([sys.executable,str(ROOT/'scripts/run_research_followup.py'),*args],capture_output=True,text=True,env=dict(os.environ,PYTHONPATH=str(ROOT/'src')+os.pathsep+str(ROOT/'scripts')))
            self.assertEqual(p.returncode,0,p.stderr);self.assertFalse(json.loads(p.stdout)['executable'])
        source=(ROOT/'scripts/run_research_followup.py').read_text(encoding='utf-8')
        self.assertNotIn('train_research_grid.py',source)
    def test_real_training_demo_sources_are_disjoint_and_preserve_test(self):
        source=ROOT/'data/processed/banking77_v1/n500'
        if not source.exists():self.skipTest('Owner private real data not part of public tests')
        train=cloud.read_rows(source/'train.jsonl');test=cloud.read_rows(source/'test.jsonl');original=copy.deepcopy(test);sets=cloud.selection(train)
        self.assertEqual(sets,cloud.selection(train));ids=[{r['id'] for r in x} for x in sets];self.assertFalse(ids[0]&ids[1]);self.assertFalse((ids[0]|ids[1])&{r['id'] for r in train[:10]})
        for selected in sets:
            self.assertEqual({r['intent'] for r in selected},set(LABELS));rows=cloud.prompted(test,selected)
            self.assertEqual([r['messages'][1:] for r in rows],[r['messages'][1:] for r in test]);self.assertEqual([r['id'] for r in rows],[r['id'] for r in test])
        self.assertEqual(original,test)
    def fixture(self,wrong=False):
        # Temporary numeric contingency fixture, never a training or model input.
        return dict(model='fixture',comparison='left_minus_right',patterns=[dict(values=[y,*([y]*5),*([((y+1)%10) if wrong else y]*5)],count=40) for y in range(10)])
    def test_bootstrap_identical_systems_exact_zero(self):
        r=local.compute(self.fixture(),10,2000,1);self.assertEqual(r['mean_difference_pp'],0);self.assertEqual(r['conditional_test_percentile95_pp'],[0,0])
    def test_bootstrap_perfect_minus_wrong_exact100(self):
        r=local.compute(self.fixture(True),10,2000,1);self.assertAlmostEqual(r['mean_difference_pp'],100);self.assertEqual(r['conditional_test_percentile95_pp'],[100,100])
    def test_invalid_predictions_remain_in_denominators(self):
        c=self.fixture()
        for row in c['patterns']:row['values'][6:]=[10]*5
        self.assertAlmostEqual(local.compute(c,10,2000,1)['mean_difference_pp'],100)
    def test_count_coverage_and_duplicate_rejected(self):
        c=self.fixture();c['patterns'][0]['count']=39
        with self.assertRaises(ValueError):local.validate(c,10)
        c=self.fixture();c['patterns'].append(copy.deepcopy(c['patterns'][0]))
        with self.assertRaises(ValueError):local.validate(c,10)
    def test_paired_seed_average_is_not_pooled_macro_f1(self):
        c=self.fixture()
        for row in c['patterns']:row['values'][1]=10
        result=local.compute(c,10,2000,1);self.assertAlmostEqual(result['mean_difference_pp'],-20);self.assertAlmostEqual(result['seed_differences_pp'][0],-100)
    def test_nonconstant_shared_test_sampling_is_reproducible(self):
        c=self.fixture();c['patterns']=[]
        for y in range(10):
            c['patterns'].extend([dict(values=[y,*([y]*5),*([10]*5)],count=20),dict(values=[y,*([10]*5),*([10]*5)],count=20)])
        r=local.compute(c,10,2000,7);self.assertEqual(r,local.compute(c,10,2000,7));self.assertAlmostEqual(r['mean_difference_pp'],200/3);self.assertAlmostEqual(r['optimization_seed_difference_sample_sd_pp'],0);self.assertGreater(r['conditional_test_percentile95_pp'][1],r['conditional_test_percentile95_pp'][0])
    def test_failed_state_cannot_auto_resume(self):
        with tempfile.TemporaryDirectory() as td,patch.object(cloud,'OUT',Path(td)),patch.object(cloud,'validate_frozen',return_value='digest'),patch.object(cloud.subprocess,'run') as process:
            cloud.fresh(Path(td)/'execution_state.json',dict(stage='failed_preserved'))
            with self.assertRaises(ValueError):cloud.run(True)
            process.assert_not_called()
    def test_pause_is_between_full_generations(self):
        with tempfile.TemporaryDirectory() as td,patch.object(cloud,'OUT',Path(td)),patch.object(cloud,'validate_frozen',return_value='digest'),patch.object(cloud.subprocess,'run') as process:
            root=Path(td);cloud.fresh(root/'execution_state.json',dict(stage='prepared_not_gpu_executed'));cloud.fresh(root/'pause.request',{})
            cloud.run(False);self.assertEqual(cloud.load(root/'execution_state.json')['stage'],'paused_between_generations');process.assert_not_called()
    def test_real_prediction_patterns_preserve_pairing_and_no_ids(self):
        source=ROOT/'data/processed/banking77_v1/n500/test.jsonl'
        if not source.exists():self.skipTest('Owner private data unavailable')
        rows=cloud.read_rows(source);pred=[dict(id=r['id'],reference=r['messages'][-1]['content'],prediction=r['messages'][-1]['content']) for r in rows]
        counts=cloud.patterns(rows,[pred]*5,[pred]*5);self.assertEqual(len(counts),10);self.assertEqual(sum(x['count'] for x in counts),400);local.validate(dict(patterns=counts),10)
        bad=copy.deepcopy(pred);bad[0]['id']='changed-fixture-id'
        with self.assertRaises(ValueError):cloud.patterns(rows,[bad]*5,[pred]*5)
    def test_archive_checksum_and_inventory_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.tar.gz'
            with tarfile.open(p,'w:gz'):pass
            p.with_name(p.name+'.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest()+'  x.tar.gz')
            with self.assertRaises(ValueError):local.extract(p)
            p.with_name(p.name+'.sha256').write_text('0'*64+'  x.tar.gz')
            with self.assertRaises(ValueError):local.extract(p)

if __name__=='__main__':unittest.main()
