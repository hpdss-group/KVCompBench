from pathlib import Path
import importlib.util,sys,unittest,random,struct
spec=importlib.util.spec_from_file_location('loom_reference',Path(__file__).parent/'api.py');api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api)

class ReferenceTests(unittest.TestCase):
 def test_all_bf16_patterns(self):
  raw=b''.join(struct.pack('<H',v) for v in range(65536))
  self.assertEqual(api.restore(api.make_frame(raw),len(raw)),raw)
 def test_tile_group_tails_and_escape_levels(self):
  book=api.default_book();rng=random.Random(7)
  for n in [0,1,7,8,9,255,256,257,1793,2048,2049,8193]:
   for highs in [book[:7],book[8:15],bytes([255]),bytes([book[0],book[8],255])]:
    raw=b''.join(bytes([rng.randrange(256),highs[i%len(highs)]]) for i in range(n))
    frame=api.make_frame(raw);self.assertEqual(api.restore(frame,len(raw)),raw)
 def test_compressed_and_fallback(self):
  raw=bytes([123,api.default_book()[0]])*8192
  frame=api.make_frame(raw);self.assertFalse(api.parse_frame(frame)['raw']);self.assertLess(len(frame),len(raw))
  raw=random.Random(9).randbytes(4096);self.assertTrue(api.parse_frame(api.make_frame(raw))['raw'])
 def test_corrupt_and_wrong_format(self):
  frame=api.make_frame(bytes([23,api.default_book()[0]])*4096)
  for changed in [frame[:2],frame[:-1],frame+b'x',bytes([frame[0]^1])+frame[1:],frame[:56]+bytes([frame[56]^1])+frame[57:]]:
   with self.assertRaises(ValueError):api.restore(changed)
  with self.assertRaises(ValueError):api.restore(frame,2)
  with self.assertRaises(ValueError):api.make_frame(b'x')
  with self.assertRaises(ValueError):api.compress(b'xx',{'dtype':'fp32'})
  body=bytearray(frame);info=api.parse_frame(frame);struct.pack_into('<I',body,api.HEADER.size+info['index'],999999)
  with self.assertRaises(ValueError):api.restore(bytes(body))
 def test_fp8_pairs(self):
  for dtype in ('fp8_e4m3fn','fp8_e5m2'):
   for raw in (bytes(range(256)),bytes(2049),bytes([255])):
    metadata={'dtype':dtype}
    self.assertEqual(api.decompress(api.compress(raw,metadata),len(raw),metadata),raw)

if __name__=='__main__':unittest.main()
