"""AutoSelection with the KVCompBench CPU-GPU or GPU-GPU route."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compression_framework"))
from input_collection import dataset_id, dataset_filename
from baseline_config import baseline_fingerprint

import argparse
import csv
import hashlib
import json
import os
import platform
import sqlite3
import statistics
import time

import torch

from autoselect import CONFIGS, choose, publish, transform

CLASSICS = {
    "GPU-GPU": ("nvcomp-lz4", "nvcomp-zstd", "nvcomp-gzip", "nvcomp-snappy", "nvcomp-ans"),
    "CPU-GPU": ("lz4", "zstd:3", "gzip", "zlib:6", "snappy", "openzl"),
}


def measure(pages, runtime, config, indices, repeats, encode_batch, decode_batch):
    from batch_decode import BatchDecoder
    from codec_timing import Encoder

    encoder = Encoder(runtime, pages[indices[0]])
    decoder = BatchDecoder(runtime)
    groups_per_decode = max(1, decode_batch // encode_batch)
    decode_span = groups_per_decode * encode_batch
    runs = []
    for _ in range(repeats):
        original = compressed = 0
        enc = dec = enc_page = dec_page = 0.0
        for start in range(0, len(indices), decode_span):
            batch = indices[start:start + decode_span]
            raw = [pages[i] for i in batch]
            parameters = [(config, pages.descriptor(i)["data_bytes"], pages.shape[-1],
                           pages.element_bytes) for i in batch]
            frames, sizes = [], []
            for offset in range(0, len(raw), encode_batch):
                source = raw[offset:offset + encode_batch]
                params = parameters[offset:offset + encode_batch]
                tick = time.perf_counter()
                transformed = [transform(page, *args) for page, args in zip(source, params)]
                forward = time.perf_counter() - tick
                joined = transformed[0] if len(transformed) == 1 else b"".join(transformed)
                frame, seconds, page_seconds, *_ = encoder.measure(joined)
                sizes.append(len(joined))
                frames.append(frame)
                enc += forward + seconds
                enc_page += forward + page_seconds
            decoded, seconds, _ = decoder.submit(frames, sizes).finish()
            for offset, output in zip(range(0, len(raw), encode_batch), decoded, strict=True):
                position = 0
                for page, args in zip(raw[offset:offset + encode_batch],
                                      parameters[offset:offset + encode_batch]):
                    end = position + len(page)
                    tick = time.perf_counter()
                    restored = transform(output[position:end], *args, inverse=True)
                    inverse = time.perf_counter() - tick
                    if restored != page:
                        raise ValueError(f"Byte mismatch in batch beginning at page {batch[0]}")
                    dec += inverse
                    dec_page += inverse
                    position = end
                if position != len(output):
                    raise ValueError("Decoded frame size mismatch")
            dec += seconds
            dec_page += decoder.page_seconds
            original += sum(sizes)
            compressed += sum(map(len, frames))
        runs.append(dict(original=original, compressed=compressed, cr=original/compressed,
                         enc=original/2**20/enc, dec=original/2**20/dec,
                         enc_page=original/2**20/enc_page, dec_page=original/2**20/dec_page))
    values = {key: statistics.median(row[key] for row in runs)
              for key in ("cr", "enc", "dec", "enc_page", "dec_page")}
    return values | dict(repeats=runs, pages=len(indices), verify=True,
                         encode_batch=encode_batch, decode_batch=decode_batch)


def batch_sizes(row):
    return int(row["encode_batch_blocks"]), int(row["decode_batch_blocks"])


def main(dataset=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("benchmark", "input", "output"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--path", choices=CLASSICS, default="GPU-GPU")
    parser.add_argument("--stage", choices=("A", "B", "C"), default="A")
    parser.add_argument("--sample", type=int, default=8)
    parser.add_argument("--encode-weight", type=float, default=0.5)
    parser.add_argument("--check-only", action="store_true",
                        help="Verify two GPU-GPU codecs with their native batch plans and exit")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--round-id")
    parser.add_argument("--probe-first", action="store_true",
                        help="Order full-slice measurements by sample values instead of "
                             "cross-codec inference")
    parser.add_argument("--probe-calibration", choices=("auto", "none", "file"), default="auto",
                        help="How to correct sample gain: auto recomputes, none never scales, "
                             "file reads --probe-calibration-file")
    parser.add_argument("--probe-calibration-file", type=Path)
    parser.add_argument("--min-full-tests", type=int, default=5)
    args = parser.parse_args()
    if args.sample < 1 or not 0 <= args.encode_weight <= 1:
        parser.error("Invalid sample count or throughput weight")
    if args.min_full_tests < 1:
        parser.error("min_full_tests must be positive")
    if args.probe_calibration == "file" and not (
            args.probe_calibration_file and args.probe_calibration_file.is_file()):
        parser.error("--probe-calibration file requires an existing --probe-calibration-file")
    probe, ranker = None, None
    if args.probe_first:
        import probe_policy
        ranker = probe_policy.ranker(args.path, args.probe_calibration,
                                     args.probe_calibration_file or "")
        probe = dict(version=probe_policy.POLICY_VERSION, mode=args.probe_calibration,
                     file=str(args.probe_calibration_file or ""),
                     min_full_tests=args.min_full_tests)
    if args.check_only and args.path != "GPU-GPU":
        parser.error("--check-only requires GPU-GPU")
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        parser.error("Set CUDA_VISIBLE_DEVICES to the local GPU to benchmark")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    root = args.benchmark.resolve()
    framework = root/"benchmark/compression_framework"
    sys.path[:0] = [str(framework), str(framework.parent)]
    from benchmark_routes import discover_routes
    from kv_pages import Pages

    from baseline_config import load_manifest

    result = args.baseline.resolve()
    manifest = load_manifest(result, args.input, dataset)
    with (result/"result.csv").open(newline="", encoding="utf-8") as handle:
        rows = {(row["dataset"], row["codec"]): row for row in csv.DictReader(handle)
                if row["dataset"] in {dataset_id(f) for f in manifest}
                and row["execution_path"] == args.path and row["validation_only"] == "False"
                and row["verified_blocks"] == row["blocks"]}
    routes_by_dtype = {}
    datasets = {}
    runtimes = {}
    omissions = {}
    for filename, spec in manifest.items():
        name = dataset_id(filename)
        if args.check_only and name != "qwen_fp8_e5m2":
            continue
        path = args.input/filename
        with path.open("rb") as file:
            digest = hashlib.sha256()
            for chunk in iter(lambda: file.read(8 * 2**20), b""):
                digest.update(chunk)
            if digest.hexdigest() != spec["sha256"]:
                raise ValueError(f"Input hash mismatch: {path}")
        pages = Pages(path, spec["layout"])
        datasets[name] = pages
        if pages.dtype not in routes_by_dtype:
            routes_by_dtype[pages.dtype] = discover_routes(root/"benchmark/compressors",
                                                          execution_device="declared", dtype=pages.dtype)
        routes = routes_by_dtype[pages.dtype]
        print("INPUT", name, len(pages), pages.block_bytes, flush=True)
        for (dataset, codec), row in rows.items():
            if dataset != name or (args.check_only and codec not in ("nvcomp-lz4", "nvcomp-zstd")):
                continue
            try:
                route = routes[codec].for_path(args.path)
                expected = (args.path, row["frame_format"], int(row["blocks"]), int(row["block_bytes"]),
                            row["page_format"])
                actual = (route.mode, route.backend_id, len(pages), pages.block_bytes,
                          pages.page_format)
                if actual != expected:
                    raise ValueError(f"Benchmark route mismatch: {actual} vs {expected}")
                from measurement_worker import isolated_gpu
                args.output.mkdir(parents=True, exist_ok=True)
                checked = isolated_gpu(dict(
                    benchmark=str(root), input=str(path), layout=spec["layout"],
                    codec=codec, execution_path=args.path, config="channel", scope="small", sample=2,
                    encode_batch=int(row["encode_batch_blocks"]),
                    decode_batch=int(row["decode_batch_blocks"]), scratch=str(args.output)))
                if not checked.get("verify"):
                    raise RuntimeError(checked.get("error"))
                runtimes[dataset, codec] = True
            except Exception as exc:
                omissions[f"{dataset}/{codec}"] = f"{type(exc).__name__}: {exc}"
                print("SKIP", dataset, codec, omissions[f"{dataset}/{codec}"], flush=True)
    if args.check_only:
        if len(runtimes) != 2:
            raise RuntimeError(f"GPU batch verification failed: {omissions}")
        return

    usable = {codec for _, codec in runtimes
              if all(key in runtimes for key in rows if key[1] == codec)}
    rows = {key: row for key, row in rows.items() if key[1] in usable}
    base = []
    for codec in dict.fromkeys(CLASSICS[args.path] + tuple(sorted(usable))):
        if codec in usable and codec.split(":")[0] not in {name.split(":")[0] for name in base}:
            base.append(codec)
        if len(base) == 5:
            break
    if not base:
        raise RuntimeError(f"No compatible working codecs: {base}; {omissions}")

    from importlib.metadata import distributions
    args.output.mkdir(parents=True, exist_ok=True)
    spec = json.dumps(dict(
        scripts={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in (Path(__file__), Path(__file__).with_name("autoselect.py"),
                           *((Path(__file__).with_name("probe_policy.py"),) if probe else ()))},
        policy=__import__("adaptive_policy").POLICY_VERSION + (
            "+" + probe["version"] if probe else ""), baseline=baseline_fingerprint(result),
        manifest=manifest, route=args.path, gpu=torch.cuda.get_device_name(),
        vram_bytes=torch.cuda.get_device_properties(0).total_memory, platform=platform.platform(),
        distributions=sorted((p.metadata.get("Name") or "", p.version) for p in distributions()),
        torch=torch.__version__, cuda=torch.version.cuda, batch="native-encode-and-decode", sample=args.sample,
        repeats=2, base=base, usable=sorted(usable),
        **({"probe": probe} if probe else {})), sort_keys=True)
    db = sqlite3.connect(args.output/"progress.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS metadata(spec TEXT PRIMARY KEY)")
    db.execute("CREATE TABLE IF NOT EXISTS results(dataset,config,codec,scope,value,when_ns,"
               "PRIMARY KEY(dataset,config,codec,scope))")
    db.execute("CREATE TABLE IF NOT EXISTS schedule(codec,stage,configs,PRIMARY KEY(codec,stage))")
    from round_state import RoundState, check_inputs
    check_inputs(db, manifest)
    from cell_identity import prepare
    rows, incompatible = prepare(db, args, manifest, rows, args.path, CONFIGS)
    round_state = RoundState(db, args.round_id, manifest)
    omissions.update(incompatible)
    usable = {codec for _, codec in rows}
    base = [codec for codec in base if codec in usable]
    db.execute("INSERT OR IGNORE INTO metadata VALUES (?)", (spec,))
    db.commit()
    (args.output/"experiment.json").write_text(spec, encoding="utf-8")
    started = round_state.started_ns
    points = publish(db, rows, args.output, args.encode_weight, started, omissions)

    def run_cells(codec, configs, scope):
        nonlocal points
        for config in configs:
            for dataset, name in rows:
                key = dataset, config, codec, scope
                if name != codec or round_state.measured(key):
                    continue
                pages = datasets[dataset]
                size = min(args.sample, len(pages))
                indices = range(len(pages)) if scope == "full" else [
                    i*(len(pages)-1)//max(1, size-1) for i in range(size)]
                try:
                    from measurement_worker import isolated_gpu
                    encode_batch, decode_batch = batch_sizes(rows[dataset, codec])
                    measured = isolated_gpu(dict(
                        benchmark=str(root), input=str(args.input / (dataset_filename(dataset))),
                        layout=manifest[dataset_filename(dataset)]["layout"], codec=codec, execution_path=args.path, config=config,
                        scope=scope, sample=args.sample, encode_batch=encode_batch,
                        decode_batch=decode_batch, scratch=str(args.output),
                        workload_1gib=bool(rows[dataset, codec].get("workload_bytes"))))
                except Exception as exc:
                    measured = dict(verify=False, error=f"{type(exc).__name__}: {exc}", traceback=__import__("traceback").format_exc())
                round_state.store(key, measured)
                points = publish(db, rows, args.output, args.encode_weight, started, omissions)
                print(*key, measured.get("cr", measured.get("error")), flush=True)

    from adaptive_policy import run_schedule
    run_schedule(db, rows, base, CONFIGS, args.stage, lambda: points,
                 lambda codec, config, scope: run_cells(codec, [config], scope),
                 get_prediction_points=lambda: round_state.prior_points(points, rows, args.encode_weight, CONFIGS),
                 progress=round_state, ranker=ranker, min_full_tests=args.min_full_tests)


if __name__ == "__main__":
    main()



