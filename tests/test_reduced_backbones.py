"""CPU-only validation of the authorized smaller operational queue."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_reduced_backbones as reduced
import run_research_analysis as original

class ReducedQueueTests(unittest.TestCase):
    def test_dispatcher_global_references_are_bound(self):
        import builtins
        import symtable
        source=Path(reduced.__file__).read_text(encoding='utf-8')
        table=symtable.symtable(source,reduced.__file__,'exec')
        bound=set(vars(reduced))|set(vars(builtins))
        def inspect(scope):
            for symbol in scope.get_symbols():
                if symbol.is_referenced() and symbol.is_global():
                    self.assertIn(symbol.get_name(),bound)
            for child in scope.get_children():inspect(child)
        for child in table.get_children():inspect(child)
        self.assertEqual(reduced.PROBES,original.PROBES)
    def test_counts_seeds_and_original_qwen_coverage(self):
        self.assertEqual(len(reduced.subset_conditions('all')),445)
        qwen=reduced.subset_conditions('qwen');self.assertEqual(len(qwen),375)
        self.assertEqual({original.name(row) for row in qwen},{original.name(row) for row in original.grid.configs('qwen3_8b')})
        others=reduced.subset_conditions('comparators');self.assertEqual(len(others),70)
        for key in ('mistral7b','phi4mini'):
            rows=[row for row in others if row['model_key']==key];self.assertEqual(len(rows),35)
            self.assertEqual(len({(row['quantization'],row['lora_r'],row['lora_alpha']) for row in rows}),7)
            for row in rows:
                peer=[item for item in rows if (item['quantization'],item['lora_r'],item['lora_alpha'])==(row['quantization'],row['lora_r'],row['lora_alpha'])]
                self.assertEqual({item['seed'] for item in peer},set(original.grid.spec()['training_seeds']))
    def test_stage_subset_preserves_all_original_scientific_commands(self):
        full={stage['name']:stage for stage in original.stages()}
        for scope,count in [('all',1793),('qwen',1505),('comparators',289)]:
            selected=reduced.subset_stages(scope);self.assertEqual(len(selected),count)
            self.assertEqual(len({stage['name'] for stage in selected}),count)
            for stage in selected:self.assertEqual(stage,full[stage['name']])
    def test_operational_scope_freeze_rejects_change(self):
        with tempfile.TemporaryDirectory() as directory,patch.object(reduced,'SCOPE_DIR',Path(directory)):
            reduced.freeze_scope('fixed');reduced.freeze_scope('fixed')
            with self.assertRaises(ValueError):reduced.freeze_scope('changed')
    def test_paused_checkpoint_is_auto_selected_without_faking_state(self):
        config=original.grid.config('qwen3_8b','int8',64,32,20261129)
        relative=original.grid.config_path(config)
        stage=dict(name=original.name(config)+'_train',command=['python','fixture_only'],outputs=['fixture'],kind='train',config=str(relative))
        with tempfile.TemporaryDirectory() as directory,patch.object(reduced,'ROOT',Path(directory)),patch.object(reduced,'OUT',Path(directory)/'control'),patch.object(reduced,'RUNS',Path(directory)/'unused'),patch.object(reduced,'lock',return_value=nullcontext()),patch.object(reduced,'check',return_value=({'fixed':1},{})),patch.object(reduced,'inputs',return_value={'fixed':1}),patch.object(reduced,'subset_conditions',return_value=[config]),patch.object(reduced,'subset_stages',return_value=[stage]),patch.object(reduced,'stages',return_value=[stage]),patch.object(reduced,'verify_large_probe'),patch.object(reduced,'disk_guard'),patch.object(reduced,'freeze_scope'),patch.object(reduced,'verify_checkpoint'),patch.object(reduced,'inputs_snapshot',return_value={}),patch.object(reduced.subprocess,'run') as launch:
            root=Path(directory);out=reduced.OUT;out.mkdir();run=root/config['output_dir'];old_checkpoint=run/'checkpoints/checkpoint-16';old_checkpoint.mkdir(parents=True)
            new_checkpoint=run/'checkpoints/checkpoint-32';new_checkpoint.mkdir()
            cfg=root/relative;cfg.parent.mkdir(parents=True);cfg.write_text(json.dumps(config))
            current_digest=reduced.digest({'fixed':1})
            reduced.fresh(out/'manifest.json',dict(inputs={'fixed':1},inputs_sha256=current_digest,stages=[stage]))
            reduced.write_json(out/'execution_state.json',dict(stage='paused_checkpoint_verified',active_stage=stage['name'],checkpoint=str(old_checkpoint)))
            reduced.fresh(out/'origins'/(original.name(config)+'.json'),dict(config_sha256=reduced.sha(cfg),run_path=config['output_dir'],inputs_sha256=current_digest))
            reduced.fresh(out/'attempts'/stage['name']/'1.started.json',dict(command='fixture'))
            def worker(command,**kwargs):
                if command[-1]=='check':return
                self.assertEqual(command[-2:],['--resume-from-checkpoint',str(old_checkpoint.resolve())])
                reduced.write_json(run/'run_status.json',dict(stage='paused_checkpoint_verified',checkpoint=str(new_checkpoint),evidence=dict(step=32)))
                reduced.write_json(run/'pause_metrics.32.json',dict(elapsed_seconds_this_session=1.,peak_allocated_bytes=1,peak_reserved_bytes=1))
            launch.side_effect=worker
            reduced.run('all',resume=True)
            state=reduced.load(out/'execution_state.json');self.assertEqual(state['stage'],'paused_checkpoint_verified');self.assertEqual(state['checkpoint'],str(new_checkpoint))

if __name__=='__main__':unittest.main()
