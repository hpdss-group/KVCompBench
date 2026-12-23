"""Schedule independent lookup tables without parallelizing adaptive decisions."""
from contextlib import contextmanager
from pathlib import Path
import json
import os
import signal
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'compression_framework'))
import time

CONTEXT = "KVCOMPBENCH_TABLE_SCHEDULER"
PARENT_LOCK = "KVCOMPBENCH_AUTOSELECTION_PARENT_LOCK"


@contextmanager
def output_lock(output):
    path = Path(output).resolve().parent / ".autoselection.lock"
    inherited = json.loads(os.environ.get(PARENT_LOCK, "null"))
    if inherited == dict(pid=os.getppid(), path=str(path)):
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    try:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0, 2)
                if handle.tell() == 0:
                    handle.write("0")
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("An AutoSelection task already owns this output directory") from error
        yield
    finally:
        handle.close()


def worker_context():
    value = os.environ.get(CONTEXT)
    if not value:
        return None
    context = json.loads(value)
    os.sched_setaffinity(0, context["cpu_affinity"])
    # Preserve the benchmark's encode-thread count rather than scaling a cell.
    import torch
    torch.set_num_threads(context["measurement_threads"])
    return context


def signal_worker(process, force=False):
    """Signal only a process group created for one of this scheduler's tables."""
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
        elif process.poll() is None:
            process.kill() if force else process.terminate()
    except ProcessLookupError:
        pass


def resources(config, jobs, threads, visible):
    if not hasattr(os, "sched_setaffinity"):
        raise RuntimeError("Parallel AutoSelection requires Linux CPU affinity")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import codec_scheduler as policy
    order = config.get("scheduler", "phase_order", fallback="gpu-first").strip()
    phases = policy.phase_sequence(order)
    workers = config.getint("scheduler", "cpu_workers", fallback=2)
    cores = config.getint("scheduler", "cpu_cores_per_worker", fallback=1)
    if workers < 1 or cores < threads:
        raise ValueError("CPU workers must be positive and cores must cover benchmark threads")
    gpu_jobs = sum(job["route"] != "CPU-CPU" for job in jobs)
    cpu_jobs = sum(job["route"] == "CPU-CPU" for job in jobs)
    workers = min(workers, cpu_jobs)
    devices = []
    if gpu_jobs:
        inventory = policy.gpu_inventory()
        inherited = os.environ.get("CUDA_VISIBLE_DEVICES")
        if inherited is not None:
            permitted = {x.strip() for x in inherited.split(",") if x.strip()}
            inventory = [x for x in inventory if x["index"] in permitted or x["uuid"] in permitted]
        devices = policy.gpu_slots(config.get("scheduler", "gpus", fallback="visible"),
                                   inventory, visible, defer_busy=True)[:gpu_jobs]
    allowed = os.sched_getaffinity(0)
    if order == "simultaneous" and workers and devices:
        slots = policy.cpu_slots(allowed, workers + len(devices), cores)
        gpu_cpu, cpu = slots[:len(devices)], slots[len(devices):]
    else:
        cpu = policy.cpu_slots(allowed, workers, cores) if workers else []
        gpu_cpu = policy.cpu_slots(allowed, len(devices), cores) if devices else []
    return dict(phases=phases, phase_order=order, cpu=cpu, gpu_cpu=gpu_cpu,
                devices=devices, threads=threads, cores=cores)


def run(jobs, plan, output, poll_seconds=.25):
    """One process per table; no two active jobs use the same GPU or CPU slot."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import codec_scheduler as policy
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    active = []
    failures = []
    state = dict(policy="autoselection-table-v1", status="running", jobs=[],
                 phase_order=plan["phase_order"], gpus=plan["devices"],
                 cpu_workers=len(plan["cpu"]), measurement_threads=plan["threads"])

    def save():
        path = output / "table-scheduler.json"
        temporary = path.with_suffix(".json.next")
        temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
        temporary.replace(path)

    def interrupted(signum, frame):
        raise InterruptedError("Table scheduler received signal " + str(signum))

    previous = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        save()
        for phase in plan["phases"]:
            pending = {gpu: [j for j in jobs if (j["route"] != "CPU-CPU") == gpu
                            and (phase is None or phase == gpu)] for gpu in (True, False)}
            slots = {True: list(range(len(plan["devices"]))), False: list(range(len(plan["cpu"])))}
            while any(pending.values()) or active:
                for gpu in (True, False):
                    while pending[gpu] and slots[gpu]:
                        slot = policy.idle_slot(plan["devices"], slots[gpu]) if gpu else slots[gpu][0]
                        if slot is None:
                            break
                        slots[gpu].remove(slot)
                        device = plan["devices"][slot] if gpu else None
                        job = pending[gpu].pop(0)
                        affinity = plan["gpu_cpu"][slot] if gpu else plan["cpu"][slot]
                        context = dict(policy=state["policy"], phase_order=plan["phase_order"],
                            phase="gpu" if gpu else "cpu", cpu_affinity=affinity,
                            gpu_uuid=device, measurement_threads=plan["threads"],
                            phase_workers=len(plan["devices"]) if gpu else len(plan["cpu"]))
                        if phase is None:
                            context["concurrency_limits"] = dict(cpu=len(plan["cpu"]), gpu=len(plan["devices"]))
                        target = Path(job["target"])
                        target.mkdir(parents=True, exist_ok=True)
                        recipe = dict(job["recipe"], scheduling=context, cuda_visible_devices=device or "")
                        (target / "parameters.json").write_text(json.dumps(recipe, indent=2), encoding="utf-8")
                        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device or "",
                                   **{CONTEXT: json.dumps(context)})
                        for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                            env[variable] = str(plan["threads"])
                        with (target / "worker.log").open("a", encoding="utf-8") as log:
                            process = subprocess.Popen(job["command"], env=env, stdout=log,
                                                       stderr=subprocess.STDOUT, start_new_session=True)
                        record = dict(route=job["route"], dataset=job["dataset"], pid=process.pid,
                                      context=context, status="running", started=time.time())
                        active.append((process, gpu, slot, record))
                        state["jobs"].append(record)
                        save()
                        print("TABLE_START", job["route"], job["dataset"], process.pid, device or "CPU", flush=True)
                for item in list(active):
                    process, gpu, slot, record = item
                    code = process.poll()
                    if code is None:
                        continue
                    active.remove(item)
                    slots[gpu].append(slot)
                    record.update(status="complete" if code == 0 else "failed", returncode=code, finished=time.time())
                    if code:
                        signal_worker(process)
                        failures.append((record["route"], record["dataset"]))
                    print("TABLE_EXIT", record["route"], record["dataset"], code, flush=True)
                    save()
                if active:
                    time.sleep(poll_seconds)
                elif pending[True]:
                    time.sleep(2)
        state.update(status="failed" if failures else "complete", finished=time.time())
        save()
        return int(bool(failures))
    except BaseException as error:
        # Each process group was created here and contains only this table's workers.
        for process, gpu, slot, record in active:
            signal_worker(process)
        for process, gpu, slot, record in active:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                signal_worker(process, force=True)
                process.wait(timeout=15)
            record.update(status="interrupted", returncode=process.returncode)
        state.update(status="interrupted", error=str(error), finished=time.time())
        save()
        raise
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
