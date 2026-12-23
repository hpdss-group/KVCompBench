"""Independent-table concurrency, resource isolation and serial compatibility."""
from pathlib import Path
import configparser
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "benchmark/autoselection"
TEST_OUTPUT = ROOT / "benchmark/output"
TEST_OUTPUT.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(CODE), str(ROOT / "benchmark"), str(ROOT / "benchmark/compression_framework")]
import table_scheduler as scheduler
import codec_scheduler as policy


class Parameters(unittest.TestCase):
    def test_resource_plan_and_visibility(self):
        c = configparser.ConfigParser()
        c.read_dict({"scheduler": dict(phase_order="simultaneous", cpu_workers="2",
                                       cpu_cores_per_worker="2", gpus="2")})
        jobs = [dict(route=r) for r in ("GPU-GPU", "GPU-GPU", "CPU-CPU", "CPU-CPU")]
        inventory = [dict(index=str(i), uuid="GPU-" + str(i), util=0, memory=0) for i in range(3)]
        with patch.object(os, "sched_setaffinity", create=True), patch.object(
                os, "sched_getaffinity", return_value=set(range(8)), create=True), patch.object(
                policy, "gpu_inventory", return_value=inventory):
            plan = scheduler.resources(c, jobs, 1, "1,2")
            self.assertEqual(plan["devices"], ["GPU-1", "GPU-2"])
            self.assertFalse(set(sum(plan["cpu"], [])) & set(sum(plan["gpu_cpu"], [])))
            self.assertEqual(plan["threads"], 1)
            with self.assertRaises(ValueError):
                scheduler.resources(c, jobs, 3, "1,2")

    def test_cpu_only_never_queries_gpu(self):
        c = configparser.ConfigParser()
        with patch.object(os, "sched_setaffinity", create=True), patch.object(
                os, "sched_getaffinity", return_value={0, 1}, create=True), patch.object(
                policy, "gpu_inventory", side_effect=AssertionError("Unexpected GPU query")):
            plan = scheduler.resources(c, [dict(route="CPU-CPU")], 1, None)
        self.assertEqual(plan["devices"], [])

    def test_default_worker_does_not_change_affinity_or_threads(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(scheduler.worker_context())

    def test_output_lock_rejects_another_writer(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            with scheduler.output_lock(Path(tmp) / "run"):
                with self.assertRaises(RuntimeError):
                    with scheduler.output_lock(Path(tmp) / "run"):
                        pass

    def test_child_recognizes_parent_output_lock(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            output = Path(tmp) / "run"
            with scheduler.output_lock(output):
                env = dict(os.environ, **{scheduler.PARENT_LOCK: json.dumps(
                    dict(pid=os.getpid(), path=str(output.parent / ".autoselection.lock")))})
                code = "import sys;sys.path.insert(0," + repr(str(CODE)) + ");from table_scheduler import output_lock\nwith output_lock(" + repr(str(output)) + "):pass"
                subprocess.run([sys.executable, "-B", "-c", code], env=env, check=True, timeout=20)

    def test_run_setting_cannot_expand_inherited_gpu_visibility(self):
        c = configparser.ConfigParser()
        c.read_dict({"scheduler": dict(gpus="ids:1")})
        cards = [dict(index=str(i), uuid="GPU-"+str(i), util=0, memory=0) for i in range(2)]
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-0"}), patch.object(
                os, "sched_setaffinity", create=True), patch.object(
                os, "sched_getaffinity", return_value={0, 1}, create=True), patch.object(
                policy, "gpu_inventory", return_value=cards):
            with self.assertRaises(ValueError):
                scheduler.resources(c, [dict(route="GPU-GPU")], 1, "GPU-1")



class Processes(unittest.TestCase):
    def exercise(self, order, fail=False, gpu_count=1, busy=False):
        allowed = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(4))
        if len(allowed) < 4:
            self.skipTest("Needs four allowed CPUs")
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            root = Path(tmp)
            script = root / "worker.py"
            script.write_text('''import json,os,time,sys
from pathlib import Path
p=Path(sys.argv[1]);c=json.loads(os.environ["KVCOMPBENCH_TABLE_SCHEDULER"])
if hasattr(os,"sched_setaffinity"):os.sched_setaffinity(0,c["cpu_affinity"])
data=dict(context=c,start=time.time(),visible=os.environ.get("CUDA_VISIBLE_DEVICES"))
if hasattr(os,"sched_getaffinity"):data["actual_affinity"]=sorted(os.sched_getaffinity(0))
time.sleep(.3)
data["end"]=time.time();(p/"observed.json").write_text(json.dumps(data))
sys.exit(int(sys.argv[2]))
''')
            jobs = []
            for i, route in enumerate(("GPU-GPU", "GPU-GPU", "CPU-GPU", "CPU-CPU", "CPU-CPU")):
                target = root / str(i)
                jobs.append(dict(route=route, dataset="ds" + str(i), target=target, recipe={},
                    command=[sys.executable, "-B", str(script), str(target), str(int(fail and i == 0))]))
            plan = dict(phases=policy.phase_sequence(order), phase_order=order,
                devices=["GPU-test" + str(i) for i in range(gpu_count)],
                gpu_cpu=[[allowed[i]] for i in range(gpu_count)],
                cpu=[[allowed[gpu_count]], [allowed[gpu_count+1]]], threads=1, cores=1)
            cards = [dict(index=str(i), uuid=device, util=0, memory=0) for i, device in enumerate(plan["devices"])]
            samples = iter([[dict(cards[0], util=6), cards[1]]]) if busy else iter([])
            with patch.object(policy, "gpu_inventory", side_effect=lambda: next(samples, cards)):
                self.assertEqual(scheduler.run(jobs, plan, root / "run", .02), int(fail))
            state = json.loads((root / "run/table-scheduler.json").read_text())
            self.assertEqual(state["status"], "failed" if fail else "complete")
            self.assertEqual(len(state["jobs"]), len(jobs))
            observations = [json.loads((job["target"] / "observed.json").read_text()) for job in jobs]
            gpu, cpu = observations[:3], observations[3:]
            if busy:
                self.assertEqual(gpu[0]["visible"], "GPU-test1")
            for device in plan["devices"]:
                on_device = [v for v in gpu if v["context"]["gpu_uuid"] == device]
                for previous, current in zip(on_device, on_device[1:]):
                    self.assertLessEqual(previous["end"], current["start"])
            if gpu_count > 1:
                self.assertTrue(gpu[0]["start"] < gpu[1]["end"] and gpu[1]["start"] < gpu[0]["end"])
            for value in observations:
                if "actual_affinity" in value:
                    self.assertEqual(value["actual_affinity"], value["context"]["cpu_affinity"])
                self.assertEqual(value["visible"], value["context"]["gpu_uuid"] or "")
            if order == "gpu-first":
                self.assertLessEqual(max(v["end"] for v in gpu), min(v["start"] for v in cpu))
            elif order == "cpu-first":
                self.assertLessEqual(max(v["end"] for v in cpu), min(v["start"] for v in gpu))
            else:
                self.assertTrue(any(a["start"] < b["end"] and b["start"] < a["end"] for a in gpu for b in cpu))

    def test_skip_busy_card(self):
        self.exercise("gpu-first", gpu_count=2, busy=True)

    def test_gpu_first(self):
        self.exercise("gpu-first")

    def test_cpu_first(self):
        self.exercise("cpu-first")

    def test_simultaneous(self):
        self.exercise("simultaneous")

    def test_failure_does_not_skip_other_tables(self):
        self.exercise("simultaneous", fail=True)

    def test_two_gpus_overlap_without_sharing_a_device(self):
        self.exercise("gpu-first", gpu_count=2)

    @unittest.skipUnless(os.name == "posix", "Process-group cleanup requires POSIX")
    def test_launch_error_terminates_its_own_active_worker(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            root = Path(tmp)
            jobs = [dict(route="CPU-CPU", dataset=str(i), target=root/str(i), recipe={},
                         command=[sys.executable, "-c", "import time; time.sleep(60)"]) for i in range(2)]
            allowed = sorted(os.sched_getaffinity(0))
            if len(allowed) < 2:
                self.skipTest("Needs two allowed CPUs")
            plan = dict(phases=(False,), phase_order="cpu-first", devices=[], gpu_cpu=[],
                        cpu=[[allowed[0]], [allowed[1]]], threads=1, cores=1)
            actual = subprocess.Popen
            children = []
            def launch(*args, **kwargs):
                if children:
                    raise RuntimeError("Injected second-launch failure")
                child = actual(*args, **kwargs)
                children.append(child)
                return child
            with patch.object(scheduler.subprocess, "Popen", side_effect=launch):
                with self.assertRaisesRegex(RuntimeError, "Injected"):
                    scheduler.run(jobs, plan, root/"run", .02)
            self.assertIsNotNone(children[0].poll())
            self.assertEqual(json.loads((root/"run/table-scheduler.json").read_text())["status"], "interrupted")


if __name__ == "__main__":
    unittest.main()
