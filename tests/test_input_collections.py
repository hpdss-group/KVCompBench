"""Collection provenance, stable identities, and standalone report snapshots."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'benchmark/compression_framework'),str(ROOT/'benchmark/autoselection'),str(ROOT/'tests')]
from input_collection import collection_snapshot, dataset_id, dataset_filename
from test_raw_only import raw_baseline
import report

class Collections(unittest.TestCase):
    def test_distinct_same_names_and_roundtrip(self):
        self.assertNotEqual(dataset_id('a/cache.pt'),dataset_id('b/cache.pt'))
        for filename in ['a/cache.pt','a%2F/cache.pt','中文/cache.pt','cache.pt']:
            self.assertEqual(dataset_filename(dataset_id(filename)),filename)
        for filename in ['../cache.pt','C:/cache.pt','/cache.pt']:
            with self.assertRaises(ValueError):collection_snapshot('.',filename)

    def test_report_keeps_readme_when_input_is_gone(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'input/capture';folder.mkdir(parents=True)
            text='# Capture\nModel: original model\n<script>alert(1)</script>'
            (folder/'README.md').write_bytes(text.encode('utf-8'))
            snapshot=collection_snapshot(root/'input','capture/cache.pt')
            self.assertEqual(snapshot['name'],'capture')
            baseline=raw_baseline(root)
            job=baseline/'job_deadbeef.json'
            job.write_text(json.dumps(dict(input_sha256='ab'*32,dataset='capture/cache.pt',dataset_metadata={'input_collection':snapshot})),encoding='utf-8')
            (folder/'README.md').unlink()
            report.render(baseline,None,root/'out',raw_only=True)
            artifact=json.loads((root/'out/results.json').read_text(encoding='utf-8'))
            self.assertEqual(artifact['datasets'][0]['input_collection']['readme']['text'],text)
            html=(ROOT/'benchmark/autoselection/report_template.html').read_text(encoding='utf-8')
            self.assertNotIn('<script>alert(1)</script>',html)
            self.assertIn("addFold('Source README',collection.readme?.text",html)
            self.assertIn('pre.textContent=content',html)

    def test_manifest_paths_and_overrides(self):
        from input_collection import apply_manifest
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'capture'
            folder.mkdir()
            (folder/'manifest.csv').write_text(
                'path,model,source\na/cache.pt,"a, b",private\nb/cache.pt,B,private\n')
            snapshot = collection_snapshot(root, 'capture/a/cache.pt')
            self.assertEqual(snapshot['comparison'], {'model': 'a, b'})
            item = {'input_file': 'capture/a/cache.pt', 'comparison': {'precision': 'BF16'}}
            other = {'input_file': 'capture/b/cache.pt'}
            report_data = {'datasets': [item, other]}
            (root/'manifest.csv').write_text('input_file,model,platform\ncapture/a/cache.pt,A,SCNet\n')
            self.assertEqual(apply_manifest(report_data, root), 1)
            self.assertEqual(item['comparison'], {'precision': 'BF16', 'model': 'A', 'platform': 'SCNet'})
            self.assertNotIn('comparison', other)
            (root/'manifest.csv').write_text('path,model\na,A\na,B\n')
            with self.assertRaises(ValueError):
                apply_manifest(report_data, root)

if __name__=='__main__':unittest.main()
