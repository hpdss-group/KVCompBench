"""Independent GPU measurement process and stratified sampling."""
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
import traceback


def sample_groups(count, sample, groups=4):
    total = min(count, sample)
    group_count = min(groups, total)
    selected = [i * (count - 1) // max(1, total - 1) for i in range(total)]
    return [selected[i::group_count] for i in range(group_count)]


def sampled_measure(measure, groups):
    values = [measure(indices) for indices in groups]
    original = sum(value["repeats"][0]["original"] for value in values)
    compressed = sum(value["repeats"][0]["compressed"] for value in values)
    output = dict(values[0])
    output.update(cr=original / compressed,
                  enc=original / sum(v["repeats"][0]["original"] / v["enc"] for v in values),
                  dec=original / sum(v["repeats"][0]["original"] / v["dec"] for v in values),
                  repeats=[dict(original=original, compressed=compressed)],
                  pages=sum(len(indices) for indices in groups),
                  sample_groups=[dict(indices=list(indices), cr=v["cr"], enc=v["enc"], dec=v["dec"])
                                 for indices, v in zip(groups, values)])
    ratios = [v["cr"] for v in values]
    output["sample_cr_se"] = statistics.stdev(ratios) / math.sqrt(len(ratios)) if len(ratios) > 1 else 0
    return output


def isolated_gpu(request, timeout=3600):
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="measurement-", dir=request["scratch"]) as directory:
        root = Path(directory)
        request_path, result_path = root / "request.json", root / "result.json"
        request_path.write_text(json.dumps(request), encoding="utf-8")
        process = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                                  str(request_path), str(result_path)],
                                 capture_output=True, text=True, timeout=timeout)
        if result_path.exists():
            result = json.loads(result_path.read_text(encoding="utf-8"))
        else:
            result = dict(verify=False, error=f"Worker exited {process.returncode}",
                          traceback=process.stderr[-20000:])
    result["elapsed_seconds"] = time.perf_counter() - started
    return result


def worker(request):
    import torch
    root = Path(request["benchmark"])
    sys.path[:0] = [str(root / "benchmark/compression_framework"), str(root / "benchmark")]
    from kv_pages import Pages
    from benchmark_routes import discover_routes
    if request["codec"] == "splitzip":
        import batch_decode
        from memory_decode import MemoryDecoder
        batch_decode.BatchDecoder = MemoryDecoder
    from autoselect_gpu import measure
    pages = Pages(Path(request["input"]), request["layout"])
    route = discover_routes(root / "benchmark/compressors",
                            execution_device="declared", dtype=pages.dtype)[request["codec"]]
    route = route.for_path(request.get("execution_path", route.mode))
    runtime = route.runtime()
    call = lambda indices: measure(pages, runtime, request["config"], indices, 2,
                                   request["encode_batch"], request["decode_batch"])
    if request["scope"] == "small":
        groups = sample_groups(len(pages), request["sample"])
        result = sampled_measure(call, groups)
        indices = sorted(i for group in groups for i in group)
    else:
        indices = range(len(pages))
        result = call(indices)
    if request.get("workload_1gib", False):
        from preprocess_workload import standardize
        return standardize(result, pages, indices, runtime, request["config"])
    return result


if __name__ == "__main__":
    request_path, result_path = map(Path, sys.argv[1:])
    try:
        result = worker(json.loads(request_path.read_text(encoding="utf-8")))
    except Exception as error:
        result = dict(verify=False, error=f"{type(error).__name__}: {error}",
                      traceback=traceback.format_exc())
    result_path.write_text(json.dumps(result), encoding="utf-8")
