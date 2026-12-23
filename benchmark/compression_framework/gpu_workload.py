"""Standard GPU throughput for max/max runs. Native records supply the ratio."""
import hashlib
import json
from pathlib import Path
from statistics import median

from codec_timing import Encoder, gpu_call

GIB = 1 << 30


def batches(pages, limit=GIB):
    parts = []
    remaining = limit
    for i in range(len(pages)):
        page = pages[i]
        while len(page) >= remaining:
            parts.append(page[:remaining])
            yield parts
            page = page[remaining:]
            parts, remaining = [], limit
        if page:
            parts.append(page)
            remaining -= len(page)
    if parts:
        i = 0
        while remaining:
            part = pages[i % len(pages)][:remaining]
            if not part:
                raise ValueError("Empty page in GPU workload")
            parts.append(part)
            remaining -= len(part)
            i += 1
        yield parts


def measure(runtime, encoder, parts):
    import torch
    frames = []
    encode_s = 0
    for part in parts:
        frame, elapsed, *_ = encoder.measure(part)
        frames.append(frame)
        encode_s += elapsed
    with torch.cuda.stream(runtime.stream):
        prepared = runtime.prepare_decode(frames, list(map(len, parts)))
        call = prepared["call"]
        call()
        runtime.stream.synchronize()
        times = []
        for _ in range(7):
            value, elapsed = gpu_call(call, runtime.stream)
            times.append(elapsed)
        outputs = prepared["finish"](value)
        if len(outputs) != len(parts):
            raise ValueError("GPU workload output count mismatch")
        for output, raw in zip(outputs, parts):
            if output.cpu().numpy().tobytes() != raw:
                raise ValueError("GPU workload byte mismatch")
        runtime.validate_decoded(parts, prepared)
    return dict(frames=len(parts), encode_s=encode_s, decode_s=times)


def standardize(row, out, runtime, pages):
    mode = row["execution_path"]
    if mode not in ("CPU-GPU", "GPU-GPU") or row["validation_only"]:
        return
    job = row["job_fingerprint"]
    version = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    cache = out / f"workload-{job}-{version}.json"
    if cache.exists():
        results = json.loads(cache.read_text())
    else:
        encoder = Encoder(runtime, pages[0])
        results = []
        for parts in batches(pages):
            if mode == "GPU-GPU":
                parts = [b"".join(parts)]
            results.append(measure(runtime, encoder, parts))
        tmp = cache.with_suffix(".tmp")
        tmp.write_text(json.dumps(results))
        tmp.replace(cache)
    total = GIB * len(results)
    row.update(native_encode_mib_s=row["encode_mib_s"], native_decode_mib_s=row["decode_mib_s"],
               workload_bytes=total, workload_batch_bytes=GIB, workload_batches=len(results),
               workload_reuse=total / row["raw_bytes"], workload_frames=sum(x["frames"] for x in results),
               workload_framing="page" if mode == "CPU-GPU" else "merged",
               workload_streams=1, workload_verified=True,
               encode_mib_s=total / 1048576 / sum(x["encode_s"] for x in results),
               decode_mib_s=total / 1048576 / sum(median(x["decode_s"]) for x in results))
    print("WORKLOAD", row["codec"], mode, total, row["decode_mib_s"], flush=True)
