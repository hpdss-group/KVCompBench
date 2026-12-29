"""Baseline input identity and measurement compatibility checks."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compression_framework"))
from input_collection import dataset_id, dataset_filename

import configparser
import csv
import hashlib
import json


def job_path(baseline, fingerprint):
    name = "job_" + fingerprint + ".json"
    direct = baseline / name
    if direct.is_file():
        return direct
    matches = list((baseline / "workers").glob("*/" + name))
    if len(matches) != 1:
        raise ValueError(f"Expected one baseline job for {fingerprint}, found {len(matches)}")
    return matches[0]


def baseline_fingerprint(baseline):
    """Structured baseline identity; ignores CSV byte layout and numeric timings."""
    with (Path(baseline) / 'result.csv').open(newline='', encoding='utf-8-sig') as handle:
        rows = list(csv.DictReader(handle))
    entries = sorted((
        dict(dataset=row['dataset'], execution_path=row['execution_path'],
             codec=row['codec'], job_fingerprint=row['job_fingerprint'])
        for row in rows
    ), key=lambda entry: (entry['dataset'], entry['execution_path'],
                          entry['codec'], entry['job_fingerprint']))
    return hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def load_manifest(baseline, input_dir, dataset=None):
    settings = configparser.ConfigParser(interpolation=None);settings.optionxform=str
    with (baseline / "settings-run.ini").open(encoding="utf-8-sig") as handle:
        settings.read_file(handle)
    with (baseline / "result.csv").open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    manifest = {}
    for filename, block_bytes in settings["benchmark_datasets"].items():
        if dataset is not None and dataset_id(filename) != dataset:
            continue
        selected = [row for row in rows if row["dataset"] == dataset_id(filename)]
        if not selected:
            raise ValueError(f"Missing raw baseline for {filename}")
        hashes = set()
        for row in selected:
            if row["validation_only"] != "False" or row["verified_blocks"] != row["blocks"]:
                raise ValueError(f"Unverified raw baseline for {filename}")
            job = job_path(baseline, row["job_fingerprint"])
            record = json.loads(job.read_text(encoding="utf-8"))
            hashes.add(record["input_sha256"])
            if record["timing"] != row["timing_version"]:
                raise ValueError(f"Timing identity mismatch for {filename}")
            if int(row["cpu_encode_threads"]) != 1:
                raise ValueError("AutoSelection currently supports one CPU encode thread")
        layout = dict(record.get('layout', {}))
        if settings.has_section('dataset:' + filename):
            layout.update(settings['dataset:' + filename])
        layout.setdefault('layout', 'auto')
        layout["block_bytes"] = int(block_bytes)
        # Raw settings precede LCM alignment; the verified rows record its result.
        for key in ("page_tokens", "block_bytes"):
            actual = {int(row[key]) for row in selected if row.get(key)}
            if len(actual) > 1:
                raise ValueError(f"Inconsistent raw page geometry for {filename}: {key}")
            if actual:
                layout[key] = actual.pop()
        digest = hashlib.sha256()
        with (input_dir / filename).open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 2**20), b""):
                digest.update(chunk)
        if hashes != {digest.hexdigest()}:
            raise ValueError(f"Input differs from raw baseline: {filename}")
        manifest[filename] = {"layout": layout, "sha256": digest.hexdigest()}
    if not manifest:
        raise ValueError("No matching dataset in baseline settings")
    return manifest


def baseline_route(root, baseline, row, record=None):
    """Resolve the current implementation matching the route actually measured raw.

    A CPU-only plugin and its GPU-frame variant may share a codec name. Select
    the same route before checking source fingerprints, never strip a GPU route
    down to CPU by changing only execution_path.
    """
    from benchmark_routes import discover_routes, configure_runtime_options
    if record is None:
        record = json.loads(job_path(Path(baseline), row['job_fingerprint']).read_text(encoding='utf-8'))
    options = record.get('options', {})
    mode = options.get('execution_path', row['execution_path'])
    settings = configparser.ConfigParser(interpolation=None);settings.optionxform=str
    settings.read(Path(baseline) / 'settings-run.ini', encoding='utf-8-sig')
    devices = ('cpu', 'declared') if mode == 'CPU-CPU' else ('declared',)
    for device in devices:
        routes = discover_routes(Path(root) / 'benchmark/compressors', execution_device=device,
                                 dtype=row['storage_dtype'])
        route = routes.get(row['codec'])
        if route is not None and mode in route.options.get('execution_paths', []):
            route = route.for_path(mode)
        if route is not None and route.mode == mode and route.backend_id == row['frame_format']:
            configure_runtime_options({route.name: route}, settings)
            return route
    raise ValueError('Raw baseline route is unavailable: ' + row['codec'] + ' / ' + mode + ' / ' + row['frame_format'])
