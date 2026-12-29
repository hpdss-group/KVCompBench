import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

BENCH = Path(__file__).resolve().parents[1] / 'benchmark'
sys.path.insert(0, str(BENCH / 'compression_framework'))
from benchmark_routes import execution_routes, select_routes


class LCRoutes(unittest.TestCase):
    names = ('lc-search', 'lc-bit2-rle', 'lc-bit4-rle', 'lc-tupl4-rre-clog')
    paths = ('CPU-CPU', 'CPU-GPU', 'GPU-CPU', 'GPU-GPU')

    def routes(self, device='declared', dtype='bf16'):
        return select_routes(BENCH / 'compressors', execution_device=device,
                             codecs=','.join(self.names), dtype=dtype)

    def test_matrix(self):
        for dtype in ('bf16', 'fp8_e4m3fn', 'fp8_e5m2'):
            routes = self.routes(dtype=dtype)
            full = execution_routes(routes, set())
            self.assertCountEqual([(r.name, r.mode) for r in full.values()],
                                  [(n, p) for n in self.names for p in self.paths])
            for path in self.paths:
                selected = execution_routes(routes, {path})
                self.assertEqual(len(selected), 4)
                self.assertTrue(all(r.mode == path for r in selected.values()))

    def test_cpu_only(self):
        routes = execution_routes(self.routes('cpu'), set())
        self.assertEqual(len(routes), 4)
        for r in routes.values():
            self.assertEqual(r.mode, 'CPU-CPU')
            self.assertIsNone(r.runtime().gpu_engine)

    def test_gpu_cpu_candidate(self):
        route = self.routes()['lc-search'].for_path('GPU-CPU')
        engine = Mock()
        engine.finish_encode.return_value = b'packed'
        with patch('torch.cuda.Stream'):
            from benchmark_routes import module_at
            api = module_at(route.folder / 'api.py')
            with patch.object(api, 'GPU', return_value=engine), \
                 patch.object(api, 'decompress', return_value=b'raw') as decode, \
                 patch('codec_timing.gpu_call', return_value=(1, 0.001)):
                runtime = route.runtime()
                runtime.measure_candidate(b'raw', [1])
                engine.prepare_encode.assert_called_once()
                engine.prepare_decode.assert_not_called()
                self.assertEqual(decode.call_count, runtime.settings['repeats'] + 1)
