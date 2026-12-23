"""Exercise resume, verification and preservation of existing input files."""
import hashlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

MODULE = Path(__file__).resolve().parents[1] / 'benchmark/dataset_download.py'
spec = importlib.util.spec_from_file_location('dataset_download', MODULE)
data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(data)


class Response(io.BytesIO):
    def __init__(self, body, status=200, headers=None):
        super().__init__(body)
        self.status = status
        self.headers = headers or {}


class DatasetDownload(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.body = b'byte-exact KV input\x00\xff' * 1024
        self.item = dict(name='input.pt', path='KVCompBench-input/input.pt', kind='tensor',
                         bytes=len(self.body), sha256=hashlib.sha256(self.body).hexdigest())
        self.item['default'] = True
        self.release = dict(repo='test/data', revision='a' * 40, files=[self.item])

    def test_download_sources_and_selections(self):
        for index, (endpoint, options) in enumerate([
            ('https://huggingface.co', []),
            ('https://hf-mirror.com', ['--mirror', '--hf-path', self.item['path']]),
            ('https://hf-mirror.com', ['--mirror', '--hf-path', 'KVCompBench-input']),
            ('https://hf-mirror.com', ['--mirror', '--datasets', 'input', '--force']),
        ]):
            with self.subTest(options=options), patch.object(data, 'load_release', return_value=self.release), \
                    patch.object(data, 'transfer') as transfer:
                transfer.side_effect = lambda url, part, size, opener: part.write_bytes(self.body)
                output = self.root / str(index)
                data.main(['download', '--output', str(output), *options])
                self.assertEqual(transfer.call_args.args[0],
                                 f"{endpoint}/datasets/test/data/resolve/{self.release['revision']}/{self.item['path']}")

    def test_mirror_is_download_only(self):
        for action in ('list', 'verify'):
            with self.assertRaises(SystemExit):
                data.main([action, '--mirror'])

    def test_resume_download_and_verified_reuse_without_network(self):
        (self.root / 'input.pt.part').write_bytes(self.body[:100])
        def opener(req, timeout):
            self.assertEqual(req.get_header('Range'), 'bytes=100-')
            self.assertTrue(req.full_url.startswith('https://hf-mirror.com/datasets/test/data/resolve/' + 'a' * 40 + '/'))
            return Response(self.body[100:], 206, {'Content-Range': f'bytes 100-{len(self.body)-1}/{len(self.body)}'})
        data.download_file(self.release, self.item, self.root, opener=opener, endpoint='https://hf-mirror.com')
        self.assertEqual((self.root / 'input.pt').read_bytes(), self.body)
        self.assertFalse((self.root / 'input.pt.part').exists())
        data.download_file(self.release, self.item, self.root,
                           opener=lambda *a, **kw: self.fail('Unnecessary download'))

    def test_server_ignoring_range_restarts_partial_instead_of_appending(self):
        (self.root / 'input.pt.part').write_bytes(b'bad prefix')
        data.download_file(self.release, self.item, self.root,
                           opener=lambda *a, **kw: Response(self.body))
        self.assertEqual((self.root / 'input.pt').read_bytes(), self.body)

    def test_bad_range_is_rejected_without_changing_partial(self):
        p = self.root / 'input.pt.part'
        p.write_bytes(b'prefix')
        with self.assertRaisesRegex(ValueError, 'Content-Range'):
            data.download_file(self.release, self.item, self.root,
                               opener=lambda *a, **kw: Response(self.body, 206, {'Content-Range':'bytes 0-1/2'}))
        self.assertEqual(p.read_bytes(), b'prefix')

    def test_existing_mismatched_file_is_preserved(self):
        p = self.root / 'input.pt'
        p.write_bytes(b'unique experiment input')
        with self.assertRaisesRegex(ValueError, 'Existing file differs'):
            data.download_file(self.release, self.item, self.root,
                               opener=lambda *a, **kw: self.fail('Must not download'))
        self.assertEqual(p.read_bytes(), b'unique experiment input')

    def test_corrupted_forced_download_never_replaces_existing_file(self):
        p = self.root / 'input.pt'
        p.write_bytes(b'original')
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            data.download_file(self.release, self.item, self.root, force=True,
                               opener=lambda *a, **kw: Response(b'x' * len(self.body)))
        self.assertEqual(p.read_bytes(), b'original')

    def test_incomplete_stream_is_retained_for_resume(self):
        part = self.root / 'input.pt.part'
        with self.assertRaisesRegex(OSError, 'Incomplete'):
            data.transfer('https://example.invalid/file', part, len(self.body),
                          opener=lambda *a, **kw: Response(self.body[:123]))
        self.assertEqual(part.read_bytes(), self.body[:123])

    def test_selection_rejects_unknown_and_keeps_metadata(self):
        meta = dict(self.item, name='manifest.json', kind='metadata')
        release = dict(self.release, files=[self.item, meta])
        self.assertEqual(data.selected_files(release, 'input'), [self.item, meta])
        with self.assertRaises(ValueError):
            data.selected_files(release, '../other')

    def test_packaged_release_has_all_tensors_and_trusted_checksums(self):
        release = data.load_release()
        self.assertEqual(sum(x['kind'] == 'tensor' for x in release['files']), 206)
        self.assertEqual(release['repo'], 'AF936/KVCompBench-KV')
        self.assertEqual(len(release['revision']), 40)

    def test_paths_and_defaults(self):
        release = data.load_release()
        def tensors(path=None):
            return [i for i in data.selected_files(release, hf_path=path) if i['kind'] == 'tensor']
        self.assertEqual(sorted(i['name'] for i in tensors()),
                         ['common_deepseek_bf16.pt', 'common_qwen_bf16.pt'])
        self.assertEqual(len(tensors('KVCompBench-input')), 6)
        root = 'SCNet-DCU-full-attention-KV-cache'
        self.assertEqual(len(tensors(root)), 200)
        models = {item['path'].rsplit('/', 1)[0] for item in tensors(root)}
        self.assertEqual(len(models), 10)
        self.assertIn(root + '/Hy4-Channel-INT4-w4a8', models)
        self.assertIn(root + '/GLM-5.3-Flash', models)
        self.assertIn(root + '/GLM-5.3-Flash-CHANNEL-INT8-w8a8-v1', models)
        self.assertIn(root + '/GLM-5.3-Flash-Channel-INT8-w8a8', models)
        self.assertIn(root + '/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8', models)
        self.assertIn(root + '/DeepSeek-V4.1-Flash-1214-Channel-INT4-w4a8-engram', models)
        for directory in models:
            with self.subTest(directory=directory):
                self.assertEqual(len(tensors(directory)), 20)
                files = data.selected_files(release, hf_path=directory)
                self.assertEqual({i['path'] for i in files if i['kind'] == 'metadata'},
                                 {directory + '/README.md', root + '/README.md', root + '/manifest.json'})
        model = root + '/Qwen3.8-27B'
        for item in release['files']:
            self.assertEqual(data.selected_files(release, hf_path=item['path']), [item])
        for bad in ('', '..', '/absolute', model[:-1], model + '/../x'):
            with self.assertRaises(ValueError):
                tensors(bad)
        self.assertEqual(len(data.selected_files(release, 'common_qwen_fp8_e4m3fn')), 4)
        with self.assertRaises(SystemExit):
            data.main(['list', '--datasets', 'x', '--hf-path', model])

    def test_offline_verify_returns_failure_for_modified_bytes(self):
        target = self.root / 'input.pt'
        target.write_bytes(self.body)
        with patch.object(data, 'load_release', return_value=self.release):
            self.assertEqual(data.main(['verify', '--output', str(self.root)]), 0)
            target.write_bytes(b'x' * len(self.body))
            self.assertEqual(data.main(['verify', '--output', str(self.root)]), 1)

    def test_force_installs_only_a_valid_replacement(self):
        target = self.root / 'input.pt'
        target.write_bytes(b'previous data')
        data.download_file(self.release, self.item, self.root, force=True,
                           opener=lambda *a, **kw: Response(self.body))
        self.assertEqual(target.read_bytes(), self.body)


if __name__ == '__main__':
    unittest.main()
