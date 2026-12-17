"""Selected local results can be merged without losing their source identity."""
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class LocalResultsMerge(unittest.TestCase):
    def test_local_merge_with_and_without_input_fingerprints(self):
        node = shutil.which('node')
        if not node:
            self.skipTest('Node.js is required to execute the browser merge helper')
        script = r"""
const assert = require('assert');
const { mergeLocalReports } = require('./viewer/import.js');
function item(source, config, mode = 'preprocessing') {
  return {
    source,
    report: {
      schema: 'kvcompbench.results.v1',
      mode,
      encode_weight: 0.5,
      groups: [{
        dataset: 'same', route: 'CPU-CPU',
        points: [{codec: 'gzip', config, scope: 'small', cr: 1, enc: 1, dec: 1, tp: 1}],
        base: ['gzip'], failures: [], omissions: {},
      }],
      configs: ['native', config],
      datasets: [{id: 'same', routes: ['CPU-CPU'], comparison_source: null}],
      details: {},
      raw_only: mode === 'raw',
      native_records: [{dataset: 'same', codec: 'gzip'}],
      tables: [{dataset: 'same', route: 'CPU-CPU'}],
      native_omissions: {},
      capabilities: [{dataset: 'same', codec: 'gzip'}],
    },
  };
}
const all = [
  item('results.json', 'bitplanes'),
  item('results.json', 'delta'),
  item('ignored.json', 'zstd'),
];
const merged = mergeLocalReports([all[0], all[1]]);
assert.strictEqual(merged.datasets.length, 2);
assert.strictEqual(new Set(merged.datasets.map(d => d.id)).size, 2);
assert.deepStrictEqual(merged.datasets.map(d => d.comparison_source), [
  'results.json #1', 'results.json #2',
]);
assert.ok(!merged.sources.some(source => source.label === 'ignored.json'));
assert.deepStrictEqual(merged.groups.map(g => g.dataset), merged.datasets.map(d => d.id));
assert.deepStrictEqual(merged.configs, ['native', 'bitplanes', 'delta']);
assert.ok(merged.native_records.every(r => r.dataset.startsWith('results.json #')));
assert.strictEqual(merged.mode, 'preprocessing');
assert.strictEqual(merged.raw_only, false);
const raw = mergeLocalReports([
  item('raw-a.json', 'native', 'raw'),
  item('raw-b.json', 'native', 'raw'),
]);
assert.strictEqual(raw.mode, 'raw');
assert.strictEqual(raw.raw_only, true);

function sample(name, codec, config = 'native', revision = 'v1') {
  const result = item(name, config, config === 'native' ? 'raw' : 'preprocessing');
  const r = result.report;
  Object.assign(r.datasets[0], {
    id: name, sha256: 'a'.repeat(64), shape: [16], storage_dtype: 'bf16',
    page_format: 'tensor', layout: 'kv', axes: 'token', kv_semantics: 'shared',
    page_tokens: '16', block_bytes: 32, pages: 1,
    measurement_environments: [{codec, installation: {revision}}],
  });
  const group = r.groups[0];
  group.dataset = name;
  group.base = [codec];
  Object.assign(group.points[0], {codec, scope: 'full', cr: config === 'native' ? 2 : 3});
  r.configs = config === 'native' ? [] : [config];
  r.native_records = [{dataset: name, codec}];
  r.capabilities = [{dataset: name + '.pt', codec}];
  r.tables = [];
  return result;
}
const a = sample('old', 'gzip'), b = sample('renamed', 'new');
const prep = sample('old', 'gzip', 'delta');
const union = mergeLocalReports([a,b,prep,a,sample('old','gzip','xor')]);
assert.strictEqual(union.datasets.length, 1);
assert.strictEqual(union.groups.length, 1);
assert.strictEqual(union.groups[0].points.length, 4);
assert.strictEqual(union.groups[0].points[0].sources.length, 2);
assert.strictEqual(union.groups[0].points[2].gain, 1.5);
assert.deepStrictEqual(union.configs, ['delta','xor']);
assert.ok(union.capabilities.every(c=>c.dataset===union.datasets[0].id));
assert.strictEqual(union.mode,'preprocessing');
assert.ok(!union.groups[0].points.some(p=>p.codec==='new' && p.config==='delta'));
assert.strictEqual(a.report.groups[0].points[0].sources, undefined);
const other = sample('old','gzip');
other.report.datasets[0].sha256 = 'b'.repeat(64);
assert.strictEqual(mergeLocalReports([a,other]).datasets.length,2);
other.report.datasets[0].sha256 = 'a'.repeat(64);
other.report.datasets[0].pages = 2;
assert.strictEqual(mergeLocalReports([a,other]).datasets.length,2);
const versioned = mergeLocalReports([a,sample('old','gzip','native','v2')]);
assert.strictEqual(new Set(versioned.groups[0].points.map(p=>p.codec)).size,2);
const changed = sample('old','gzip');
changed.report.groups[0].points[0].enc = 2;
const conflict = mergeLocalReports([a,changed,prep]);
assert.strictEqual(conflict.conflicts,1);
assert.strictEqual(conflict.groups[0].conflicts[0].variants.length,2);
assert.strictEqual(conflict.groups[0].points.length,1);
assert.strictEqual(conflict.groups[0].points[0].gain,undefined);
changed.report.groups[0].points = [];
changed.report.groups[0].failures = [{codec:'gzip',config:'native',scope:'full',error:'failed'}];
const recovered = mergeLocalReports([changed,a]).groups[0];
assert.strictEqual(recovered.points.length,1);
assert.strictEqual(recovered.failures.length,1);
b.report.encode_weight = 1;
b.report.groups[0].points[0].enc = 2;
const weighted = mergeLocalReports([a,b]);
assert.ok(weighted.reweighted);
assert.strictEqual(weighted.groups[0].points[1].tp,4/3);
"""
        result = subprocess.run(
            [node, '-e', script],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
