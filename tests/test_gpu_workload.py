import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark" / "compression_framework"))
from gpu_workload import batches


class GPUWorkloadTest(unittest.TestCase):
    def test_page_boundaries(self):
        self.assertEqual(list(batches([b"abc", b"de"], 7)), [[b"abc", b"de", b"ab"]])
        self.assertEqual(list(batches([b"abcd", b"ef"], 3)), [[b"abc"], [b"d", b"ef"]])

    def test_split_and_cycle(self):
        for n in range(1, 50):
            raw = bytes(range(n))
            for size in range(1, 20):
                pages = [raw[i:i+size] for i in range(0, n, size)]
                result = list(batches(pages, 8))
                self.assertTrue(all(sum(map(len, x)) == 8 for x in result))
                self.assertEqual(len(result), (n + 7) // 8)
                self.assertEqual(b"".join(map(b"".join, result)), (raw * 8)[:len(result) * 8])


if __name__ == "__main__":
    unittest.main()
