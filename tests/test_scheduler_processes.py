"""Linux subprocess tests of scheduling order, overlap, isolation and failure cleanup."""
from pathlib import Path
from types import SimpleNamespace,ModuleType
from unittest.mock import patch
import importlib.util,json,os,subprocess,sys,tempfile,unittest
spec=importlib.util.spec_from_file_location('scheduler_under_test',Path(__file__).resolve().parents[1] / 'benchmark'/'compression_framework'/'codec_scheduler.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

@unittest.skipUnless(hasattr(os,'sched_setaffinity'),'Linux affinity required')
class ProcessTests(unittest.TestCase):
 def exercise(self,order,fail=False,busy=False):
  allowed=sorted(os.sched_getaffinity(0))
  if len(allowed)<3:self.skipTest('Needs three allowed logical CPUs')
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
   root=Path(tmp);(root/'benchmark').mkdir();config=root/'settings.ini';out=root/'benchmark/output/test'
   config.write_text('[benchmark]\ncpu_encode_threads=1\n[scheduler]\nenabled=true\nphase_order='+order+'\ncpu_workers=2\ncpu_cores_per_worker=1\ngpus=auto\n')
   routes=ModuleType('benchmark_routes');routes.select_routes=lambda *a,**kw:{n:SimpleNamespace(mode=mode) for n,mode in [('cpu-a','CPU-CPU'),('cpu-b','CPU-CPU'),('cpu-c','CPU-CPU'),('gpu-a','GPU-GPU'),('gpu-b','GPU-GPU')]}
   layout=ModuleType('page_alignment');layout.aligned_dataset_configs=lambda *a:{'sample.pt':{'layout':'kv','dtype':'bf16'}}
   actual_popen=subprocess.Popen;children=[];merges=[]
   code="""import os,sys,json,time
from pathlib import Path
context=json.loads(os.environ['KVBENCH_SCHEDULER_CONTEXT']);os.sched_setaffinity(0,context['cpu_affinity'])
folder=Path(sys.argv[1]);name=sys.argv[2]
(folder/'observed.json').write_text(json.dumps({'context':context,'affinity':sorted(os.sched_getaffinity(0)),'gpu':os.environ.get('CUDA_VISIBLE_DEVICES')}))
time.sleep(0.5)
if sys.argv[3]=='1' and name=='cpu-a':sys.exit(3)
(folder/'done').write_text('ok')
"""
   def launch(command,**kwargs):
    folder=command[command.index('--output')+1];name=command[command.index('--codecs')+1]
    p=actual_popen([sys.executable,'-B','-c',code,folder,name,str(int(fail))],**kwargs);children.append(p);return p
   def merge(root,out,folders,config):
    self.assertTrue(all((p/'done').exists() for p in folders));self.assertTrue(all(p.poll() is not None for p in children));merges.append(len(folders));return len(folders)
   args=SimpleNamespace(root=root,cpu_only=False,codecs=None,validate_only=False)
   inventory=[dict(index='0',uuid='GPU-test0',util=0,memory=0)]
   samples=iter([inventory,[dict(inventory[0],memory=257)]]) if busy else iter([])
   with patch.dict(sys.modules,{'benchmark_routes':routes,'page_alignment':layout}),patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'GPU-test0'}),patch.object(m,'gpu_inventory',side_effect=lambda:next(samples,inventory)),patch.object(m.subprocess,'Popen',side_effect=launch),patch.object(m,'merge_results',side_effect=merge):
    if fail:
     with self.assertRaises(RuntimeError):m.run(args,config,out)
    else:m.run(args,config,out)
   state=json.loads((out/'scheduler.json').read_text());self.assertFalse((out/'scheduler.lock').exists());self.assertTrue(all(p.poll() is not None for p in children))
   if fail:self.assertEqual(state['status'],'failed');return
   self.assertEqual(state['status'],'complete');self.assertEqual(len(state['jobs']),5)
   gpu=[j for j in state['jobs'] if j['context']['phase']=='gpu'];cpu=[j for j in state['jobs'] if j['context']['phase']=='cpu']
   self.assertTrue(all(j['returncode']==0 for j in state['jobs']))
   for j in state['jobs']:
    observed=json.loads((out/j['output']/'observed.json').read_text());self.assertEqual(observed['affinity'],j['context']['cpu_affinity'])
    self.assertEqual(observed['gpu'],'GPU-test0' if j['context']['phase']=='gpu' else '')
   if order=='simultaneous':
    self.assertTrue(any(a['started']<b['finished'] and b['started']<a['finished'] for a in cpu for b in gpu))
    self.assertFalse(set(sum((j['context']['cpu_affinity'] for j in cpu),[])) & set(sum((j['context']['cpu_affinity'] for j in gpu),[])))
    self.assertEqual(len(merges),1)
    for j in state['jobs']:self.assertEqual(j['context']['concurrency_limits'],{'cpu':2,'gpu':1})
   elif order=='gpu-first':self.assertLessEqual(max(j['finished'] for j in gpu),min(j['started'] for j in cpu))
   else:self.assertLessEqual(max(j['finished'] for j in cpu),min(j['started'] for j in gpu))
 def test_simultaneous(self):self.exercise('simultaneous')
 def test_busy_retry(self):self.exercise('gpu-first',busy=True)
 def test_gpu_first(self):self.exercise('gpu-first')
 def test_cpu_first(self):self.exercise('cpu-first')
 def test_failure_cleanup(self):self.exercise('simultaneous',True)

if __name__=='__main__':unittest.main()
