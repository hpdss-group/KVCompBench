"""Show publishes chosen artifacts, with self-contained input provenance."""
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'benchmark/autoselection'), str(ROOT/'benchmark/compression_framework'), str(ROOT/'tests')]
from test_raw_only import raw_baseline
import report
spec = importlib.util.spec_from_file_location('show_site', ROOT/'scripts/build_report_site.py')
site = importlib.util.module_from_spec(spec)
spec.loader.exec_module(site)


class Showcase(unittest.TestCase):
    def test_result_carries_input_metadata_without_input_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline = raw_baseline(Path(tmp))
            metadata = {'bundle_records': 1, 'records': [{'id': 'sample/prefill/rank0', 'dtype': 'torch.float32', 'shape': [48, 1, 24, 128, 128], 'source_sha256': 'cd'*32, 'metadata': {'display_name': 'My recurrent state', 'model_name': 'My actual model', 'provenance': {'source': 'My capture'}}}]}
            (baseline/'job_deadbeef.json').write_text(json.dumps(dict(input_sha256='ab'*32, shape=[1024], dataset='common_qwen_bf16.pt', dataset_metadata=metadata)), encoding='utf-8')
            with (baseline/'settings-run.ini').open('a', encoding='utf-8') as f:
                f.write('display_name = Incorrect config label\nmodel = Incorrect config model\nsource = Incorrect config source\n')
            report.render(baseline, None, Path(tmp)/'out', raw_only=True)
            artifact = json.loads((Path(tmp)/'out/results.json').read_text(encoding='utf-8'))
            item = artifact['datasets'][0]
            self.assertEqual(item['display_name'], 'My recurrent state')
            self.assertEqual(item['model'], 'My actual model')
            self.assertEqual(item['source'], 'My capture')
            self.assertEqual(item['input_metadata'], metadata)
            self.assertEqual(item['original_dtypes'], ['torch.float32'])
            self.assertEqual(item['record_count'], 1)
            self.assertEqual(item['sha256'], 'ab'*32)
            self.assertEqual(item['shape'], [1024])
            self.assertEqual(item['input_information']['model'][0]['path'], 'input_metadata.records[0].metadata.model_name')

    def test_missing_and_conflicting_source_information_is_not_invented(self):
        self.assertFalse(report.display_labels('common_qwen_bf16', 'bf16')[0])
        fields = report.input_information({'records': [{'metadata': {'model': 'A'}}, {'metadata': {'model': 'B'}}]})
        self.assertEqual({x['value'] for x in fields['model']}, {'A', 'B'})
        self.assertEqual(fields['source'], [])

    def test_metadata_snapshot_preserves_input_fields_without_tensor_values(self):
        import torch
        from input_metadata import metadata_snapshot
        metadata = metadata_snapshot({'data': torch.ones(8), 'source': 'Original capture', 'provenance': {'revision': 'r1'}, 'unknown_custom_field': [1, 2], 'small_tensor': torch.ones(2)})
        self.assertNotIn('data', metadata)
        self.assertEqual(metadata['source'], 'Original capture')
        self.assertEqual(metadata['provenance'], {'revision': 'r1'})
        self.assertEqual(metadata['unknown_custom_field'], [1, 2])
        self.assertEqual(metadata['small_tensor'], {'tensor_metadata': True, 'dtype': 'torch.float32', 'shape': [2]})

    def test_build_only_publishes_selected_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(ROOT/'viewer', root/'viewer')
            shutil.copytree(ROOT/'benchmark/autoselection', root/'benchmark/autoselection')
            baseline = raw_baseline(root)
            report.render(baseline, None, root/'benchmark/output/private', raw_only=True)
            selected = root/'show/my experiment #1'
            selected.mkdir(parents=True)
            shutil.copyfile(root/'benchmark/output/private/results.json', selected/'results.json')
            (root/'show/default.txt').write_text('my experiment #1\n', encoding='utf-8')
            (selected/'private.log').write_text('not public')
            with patch.object(site, 'ROOT', root):
                site.build(root/'site')
            catalog = json.loads((root/'site/show/index.json').read_text(encoding='utf-8'))
            self.assertTrue(catalog['results'][0]['default'])
            self.assertEqual(catalog['results'][0]['title'], 'my experiment #1')
            self.assertTrue((root/'site/show/my experiment #1/results.json').exists())
            self.assertFalse((root/'site/show/my experiment #1/private.log').exists())
            self.assertFalse((root/'site/benchmark').exists())

    def test_validation_only_cannot_be_published_as_performance(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'results.json'
            path.write_text(json.dumps(dict(schema='kvcompbench.results.v1', mode='raw', raw_only=True, groups=[], datasets=[], configs=[], native_records=[], tables=[])))
            with self.assertRaisesRegex(ValueError, 'complete performance'):
                site.showcase_files(Path(tmp))


if __name__ == '__main__':
    unittest.main()
