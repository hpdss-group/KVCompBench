"""Website reports must come from output, and old AST identities remain strict."""
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmark/autoselection'))
import cell_identity
spec = importlib.util.spec_from_file_location('report_site', ROOT / 'scripts/build_report_site.py')
site = importlib.util.module_from_spec(spec)
spec.loader.exec_module(site)


class WebsiteSource(unittest.TestCase):
    def test_research_article_and_assets_are_published_with_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            reports = root / 'benchmark/output'
            reports.mkdir(parents=True)
            (reports / 'index.html').write_bytes(b'current auto')
            (reports / 'heatmap.html').write_bytes(b'current raw')
            article = root / 'blog/fp8-lossless-2026'
            (article / 'figures').mkdir(parents=True)
            assets = {'index.html': b'research article', 'style.css': b'css',
                      'engagement.js': b'js', 'figures/example.png': b'png bytes'}
            for name, data in assets.items():
                (article / name).write_bytes(data)
            with patch.object(site, 'ROOT', root), patch.object(site.subprocess, 'run'):
                site.build(root / 'site')
            for name, data in assets.items():
                self.assertEqual((root / 'site/blog/fp8-lossless-2026' / name).read_bytes(), data)
            self.assertEqual((root / 'site/index.html').read_bytes(), b'current auto')
            self.assertEqual((root / 'site/heatmap.html').read_bytes(), b'current raw')

    def test_stale_docs_are_never_used_as_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / 'benchmark/output/raw/full'
            auto = root / 'benchmark/output'
            raw.mkdir(parents=True)
            auto.mkdir(parents=True, exist_ok=True)
            (auto / 'heatmap.html').write_bytes(b'current raw')
            (auto / 'index.html').write_bytes(b'current auto\r\n')
            (root / 'docs').mkdir()
            (root / 'docs/index.html').write_bytes(b'stale docs')
            with patch.object(site, 'ROOT', root), patch.object(site.subprocess, 'run') as command:
                site.build(root / 'site')
            self.assertEqual(command.call_count, 2)
            self.assertEqual((root / 'site/index.html').read_bytes(), b'current auto\n')
            self.assertEqual((root / 'site/heatmap.html').read_bytes(), b'current raw')
            self.assertEqual((root / 'docs/index.html').read_bytes(), b'stale docs')

    def test_full_snapshot_is_preferred_for_site_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            reports = root / 'benchmark/output'
            (reports / 'auto/full/run').mkdir(parents=True)
            (reports / 'auto/bf16/run').mkdir(parents=True)
            (reports / 'index.html').write_text('auto')
            (reports / 'heatmap.html').write_text('raw')
            with patch.object(site, 'ROOT', root), patch.object(site.subprocess, 'run') as command:
                site.build(root / 'site')
            arguments = command.call_args_list[0].args[0]
            self.assertEqual(arguments[arguments.index('--run-dir') + 1],
                             str(reports / 'auto/full/run'))

    def test_old_ast_identity_accepts_same_code_but_rejects_modified_transform(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            code = root / 'code'
            code.mkdir()
            implementation = code / 'autoselect.py'
            implementation.write_text('def transform(raw):\n    return raw\n', encoding='utf-8')
            saved = cell_identity.method_contract(code, 'bitplanes', legacy_ast=True)
            table = root / 'run/CPU-CPU/dataset'
            table.mkdir(parents=True)
            (table / 'table.json').write_text(json.dumps({'measurements': [dict(config='bitplanes', codec='gzip', scope='small', verify=True)]}))
            database = sqlite3.connect(table / 'progress.sqlite')
            database.execute('CREATE TABLE cell_identity (dataset, config, codec, scope, value)')
            database.execute('INSERT INTO cell_identity VALUES (?,?,?,?,?)', ('dataset','bitplanes','gzip','small',json.dumps(dict(baseline={},preprocessing=saved))))
            database.commit()
            database.close()
            baseline = root / 'raw'
            baseline.mkdir()
            (baseline / 'result.csv').write_text('dataset,execution_path,codec\ndataset,CPU-CPU,gzip\n')
            original = cell_identity.method_contract
            with patch.object(cell_identity, 'baseline_contract', return_value={}), patch.object(
                    cell_identity, 'method_contract', side_effect=lambda folder, config, **kw: original(code, config, **kw)):
                cell_identity.check_report(root / 'run', baseline)
                implementation.write_text('def transform(raw):\n    return raw[::-1]\n', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'Preprocessing changed'):
                    cell_identity.check_report(root / 'run', baseline)


if __name__ == '__main__':
    unittest.main()
