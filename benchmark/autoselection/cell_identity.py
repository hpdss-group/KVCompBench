"""Per-cell measurement contracts, installation provenance and audit-preserving invalidation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compression_framework"))
from input_collection import dataset_id, dataset_filename

import ast
from contextlib import closing
import hashlib
import json
import platform
import sqlite3
import time

SCHEMA = "autoselection-cell-v2"
LEGACY_SCHEMA = "autoselection-cell-v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def method_contract(folder, config, legacy_ast=False):
    from preprocessing_configs import COMPOSITIONS
    tree = ast.parse((Path(folder) / "autoselect.py").read_text(encoding="utf-8"))
    transform = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "transform")
    if legacy_ast:
        # Python 3.12 adds empty type_params; 3.13 omits empty fields in dumps.
        # Reproduce the saved Python 3.10 representation without dropping type parameters.
        for node in ast.walk(transform):
            if "type_params" in node._fields and not node.type_params:
                node._fields = tuple(name for name in node._fields if name != "type_params")
    dump_options = {"show_empty": True} if legacy_ast and sys.version_info >= (3, 13) else {}
    return dict(config=config, composition=list(COMPOSITIONS[config]) if config in COMPOSITIONS else None,
                implementation=hashlib.sha256(ast.dump(transform, include_attributes=False, **dump_options).encode()).hexdigest())



def measurement_contract(folder, route, codec=None, workload=False):
    selected = {"autoselect.py": {"measure"}} if route == "CPU-CPU" else {
        "autoselect_gpu.py": {"measure", "batch_sizes"}}
    selected["measurement_worker.py"] = {"sample_groups", "sampled_measure", "worker"}
    if codec == "splitzip" and route != "CPU-CPU":
        selected["memory_decode.py"] = {"MemoryDecoder"}
    class CodecHook(ast.NodeTransformer):
        def visit_If(self, node):
            test = ast.parse('request["codec"] == "splitzip"', mode="eval").body
            if ast.dump(node.test, include_attributes=False) == ast.dump(test, include_attributes=False):
                return self.generic_visit(node) if codec == "splitzip" else None
            return self.generic_visit(node)
    result = {}
    for name, functions in selected.items():
        tree = CodecHook().visit(ast.parse((Path(folder) / name).read_text(encoding="utf-8")))
        result[name] = [ast.dump(node, include_attributes=False) for node in tree.body
                        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in functions]
    if workload and route != "CPU-CPU":
        result["workload"] = [(Path(folder) / "preprocess_workload.py").read_text(),
                              (Path(folder).parent / "compression_framework/gpu_workload.py").read_text()]
    return digest(result)

def baseline_contract(baseline, row):
    """Compact native baseline identity used by preprocessing cells."""
    from baseline_config import job_path
    job = job_path(Path(baseline), row["job_fingerprint"])
    record = json.loads(job.read_text(encoding="utf-8"))
    layers = record.get("measurement_layers") or {}
    encode_layer = layers.get("encode") if isinstance(layers, dict) else None
    value = dict(
        schema="autoselection-baseline-v2",
        job_fingerprint=row["job_fingerprint"],
        input_sha256=record["input_sha256"],
        data_id=encode_layer.get("data") if isinstance(encode_layer, dict) else None,
        encode_id=row.get("encode_job") or None,
    )
    return dict(value, id=digest(value))


def legacy_baseline_contract(baseline, row):
    """Pre-v2 baseline contract retained only for validating historical reports."""
    from baseline_config import job_path
    job = job_path(Path(baseline), row["job_fingerprint"])
    record = json.loads(job.read_text(encoding="utf-8"))
    # Numerical raw measurements and report paths never affect compatibility.
    keys = ("dataset", "execution_path", "frame_format", "page_format", "storage_dtype",
            "layout", "page_tokens", "block_bytes", "blocks", "cpu_encode_threads",
            "encode_batch_blocks", "decode_batch_blocks", "decode_batch_kind", "timing_version",
            "encode_timing_scope", "decode_timing_scope")
    contract = {key: row.get(key) for key in keys}
    contract["input_sha256"] = record["input_sha256"]
    contract["layers"] = record.get("measurement_layers") or {
        key: record.get(key) for key in ("installation", "source", "framework", "environment", "options")}
    return contract


def build_cell_identity(baseline, preprocessing, measurement, sampling, repeats,
                        memory_policy=None, run_condition=None):
    """Compose the canonical preprocessing cell identity from reusable contracts."""
    method = dict(schema="autoselection-method-v2", preprocessing=preprocessing,
                  measurement=measurement, sampling=sampling, repeats=repeats)
    if memory_policy is not None:
        method["memory_policy"] = memory_policy
    method["id"] = digest(method)
    core = dict(schema=SCHEMA, baseline_id=baseline["id"], method_id=method["id"])
    result = dict(core, cell_id=digest(core), baseline=baseline, method=method)
    if run_condition is not None:
        result["run_condition"] = run_condition
    return result


def comparable(identity, scope):
    """Return the canonical reuse key, with legacy identity fallback."""
    if isinstance(identity, dict) and identity.get("schema") == SCHEMA and identity.get("cell_id"):
        return dict(schema=SCHEMA, cell_id=identity["cell_id"])
    if scope != "small" or not isinstance(identity, dict):
        return identity
    value = dict(identity)
    value.pop("scheduling", None)
    return value


def reconcile(database, expected, configs=None):
    database.execute("CREATE TABLE IF NOT EXISTS cell_identity(dataset,config,codec,scope,identity TEXT,"
                     "PRIMARY KEY(dataset,config,codec,scope))")
    database.execute("CREATE TABLE IF NOT EXISTS invalidated_cells(dataset,config,codec,scope,value,when_ns,"
                     "identity,reason,invalidated_ns)")
    counts = dict(reused=0, invalidated=0, failed=0)
    identities = {tuple(row[:4]): row[4] for row in database.execute("SELECT * FROM cell_identity")}
    records = database.execute("SELECT * FROM results").fetchall()
    reused = set()
    with database:
        for record in records:
            key = tuple(record[:4])
            if configs is not None and key[1] not in configs:
                continue
            old = identities.get(key)
            new = expected.get(key)
            success = json.loads(record[4]).get("verify", False)
            if success and old is not None and new is not None and \
                    comparable(json.loads(old), key[3]) == comparable(new, key[3]):
                counts["reused"] += 1
                reused.add(key)
                continue
            reason = "failed measurement" if not success else "missing identity" if old is None else "contract changed"
            database.execute("INSERT INTO invalidated_cells VALUES (?,?,?,?,?,?,?,?,?)",
                             (*record, old, reason, time.time_ns()))
            database.execute("DELETE FROM results WHERE dataset=? AND config=? AND codec=? AND scope=?", key)
            counts["failed" if not success else "invalidated"] += 1
        for key, identity in expected.items():
            if key in reused:
                # Keep the contract of the measurement that produced the value.
                continue
            database.execute("INSERT OR REPLACE INTO cell_identity VALUES (?,?,?,?,?)",
                             (*key, json.dumps(identity, sort_keys=True)))
        # Scheduling decisions depend on the current measurements and baseline.
        database.execute("DELETE FROM schedule")
    return counts


def prepare(database, args, manifest, rows, route_name, configs):
    from baseline_config import baseline_route, job_path
    from codec_manager import identity
    from measurement_identity import portable_installation, stage_sources, semantic_digest
    root = args.benchmark.resolve()
    framework = root / "benchmark/compression_framework"
    expected, provenance, failures = {}, {}, {}
    sampling = getattr(args, "sample", getattr(args, "small_per_file", 8))
    for (dataset, codec), row in rows.items():
        spec = manifest[dataset_filename(dataset)]
        try:
            record = json.loads(job_path(args.baseline, row["job_fingerprint"]).read_text())
            route = baseline_route(root, args.baseline, row, record)
            installed = identity(codec, gpu=route_name != "CPU-CPU", enforce=True,
                                 directory=root / "benchmark/compressors")
            # Compare selected runtime distributions and native artifacts to the raw baseline.
            from measurement_identity import portable_installation
            baseline_install = portable_installation(record["installation"])
            current_install = portable_installation(installed)
            if baseline_install.get("revision") != current_install.get("revision"):
                raise ValueError("Raw baseline upstream revision differs")
            for key in ("artifacts", "distributions", "imports"):
                old = baseline_install.get(key, {})
                for name, value in current_install.get(key, {}).items():
                    if old.get(name) != value:
                        raise ValueError("Raw baseline installation differs: " + key + "/" + name)
            sources = dict(encode=stage_sources(root, route, "encode"),
                           decode=stage_sources(root, route, "decode"),
                           pages=semantic_digest(framework / "kv_pages.py"),
                           timing=semantic_digest(framework / "codec_timing.py"))
            layers = record.get("measurement_layers", {})
            for stage in ("encode", "decode"):
                baseline_sources = layers.get(stage, {}).get("source", {})
                if any(baseline_sources.get(name) != value for name, value in sources[stage].items()):
                    raise ValueError("Raw baseline implementation differs: " + stage)
            if layers.get("data", {}).get("implementation") != sources["pages"]:
                raise ValueError("Raw baseline paging implementation differs")
            import torch
            import numpy
            machine = dict(host=platform.node(), system=platform.platform(), processor=platform.processor(),
                           python=sys.version, torch=torch.__version__, numpy=numpy.__version__)
            for key in ("python", "torch"):
                if record["environment"].get(key) != machine[key]:
                    raise ValueError("Raw baseline runtime differs: " + key)
            if route_name != "CPU-CPU":
                import torch
                device = torch.cuda.get_device_properties(0)
                machine.update(gpu=device.name, capability=list(torch.cuda.get_device_capability(0)),
                               vram=device.total_memory, cuda=torch.version.cuda)
            provenance[dataset + "/" + codec] = installed
            base = baseline_contract(args.baseline, row)
            for config in configs:
                preprocessing = method_contract(Path(__file__).parent, config)
                for scope in ("small", "full"):
                    current_sampling = dict(
                        scope=scope, count=sampling if scope == "small" else None,
                        version="stratified-four-groups-v1"
                    )
                    measurement = measurement_contract(Path(__file__).parent, route_name, codec, bool(row.get("workload_bytes")))
                    memory_policy = "synchronized-warmup-release-v1" if (
                        codec == "splitzip" and route_name != "CPU-CPU"
                    ) else None
                    import os
                    schedule_raw = os.environ.get("KVCOMPBENCH_TABLE_SCHEDULER")
                    run_condition = json.loads(schedule_raw) if schedule_raw else None
                    expected[dataset, config, codec, scope] = build_cell_identity(
                        base, preprocessing, measurement, current_sampling, 2,
                        memory_policy=memory_policy, run_condition=run_condition
                    )
        except Exception as error:
            failures[dataset + "/" + codec] = f"{type(error).__name__}: {error}"
    counts = reconcile(database, expected, configs)
    allowed = {(dataset, codec) for dataset, config, codec, scope in expected}
    rows = {key: value for key, value in rows.items() if key in allowed}
    payload = dict(schema=SCHEMA, counts=counts, omissions=failures, installations=provenance)
    (args.output / "reuse-audit.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("CELL_REUSE", json.dumps(counts), "incompatible_codecs", len(failures), flush=True)
    if not rows:
        raise ValueError("No compatible installed codecs. See reuse-audit.json and kvbench.py doctor.")
    return rows, failures


def check_report(run_dir, baseline):
    """Reject successful results whose baseline/method identities cannot be established."""
    run_dir = Path(run_dir).resolve()
    baseline = Path(baseline).resolve()
    rows = {}
    import csv
    with (Path(baseline) / "result.csv").open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            rows[row["dataset"], row["execution_path"], row["codec"]] = row
    dataset_names = {key[0] for key in rows}
    # Baseline and method contracts only depend on the codec row and config name.
    contracts = {}
    legacy_contracts = {}
    preprocessors = {}
    measurements = {}
    folder = Path(__file__).parent
    def baseline_identity(dataset, route, codec, row):
        key = dataset, route, codec
        if key not in contracts:
            contracts[key] = baseline_contract(baseline, row)
        return contracts[key]
    def legacy_baseline_identity(dataset, route, codec, row):
        key = dataset, route, codec
        if key not in legacy_contracts:
            legacy_contracts[key] = (
                legacy_baseline_contract(baseline, row)
                if row.get("job_fingerprint") else baseline_contract(baseline, row)
            )
        return legacy_contracts[key]
    def preprocessing(config, legacy=False):
        key = config, legacy
        if key not in preprocessors:
            preprocessors[key] = method_contract(folder, config, legacy_ast=legacy)
        return preprocessors[key]
    def measurement(route, codec, workload):
        key = route, codec, workload
        if key not in measurements:
            measurements[key] = measurement_contract(folder, route, codec, workload)
        return measurements[key]
    for table in Path(run_dir).glob("*/*/table.json"):
        route, dataset = table.parent.parent.name, table.parent.name
        if dataset not in dataset_names:
            continue
        path = table.with_name("progress.sqlite")
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as database:
            try:
                identities = {tuple(r[:4]): json.loads(r[4]) for r in database.execute("SELECT * FROM cell_identity")}
            except sqlite3.OperationalError as error:
                raise ValueError(f"Legacy results have no cell identities: {table.parent}") from error
        for item in json.loads(table.read_text(encoding="utf-8"))["measurements"]:
            if not item.get("verify"):
                continue
            row = rows.get((dataset, route, item["codec"]))
            key = dataset, item["config"], item["codec"], item["scope"]
            saved = identities.get(key)
            if row is None or saved is None:
                raise ValueError(f"Missing baseline or identity for {key}; run autoselect to validate and supplement")
            if saved.get("schema") == SCHEMA:
                if saved.get("baseline") != baseline_identity(dataset, route, item["codec"], row):
                    raise ValueError(f"Baseline changed for {key}; run autoselect to validate and supplement")
                saved_method = saved.get("method", {})
                if saved_method.get("preprocessing") != preprocessing(item["config"]):
                    if saved_method.get("preprocessing") != preprocessing(item["config"], legacy=True):
                        raise ValueError(f"Preprocessing changed for {key}; run autoselect first")
                if saved_method.get("measurement") != measurement(route, item["codec"], bool(row.get("workload_bytes"))):
                    raise ValueError(f"Measurement changed for {key}; run autoselect first")
                expected_memory = "synchronized-warmup-release-v1" if (
                    item["codec"] == "splitzip" and route != "CPU-CPU") else None
                if saved_method.get("memory_policy") != expected_memory:
                    raise ValueError(f"Memory policy changed for {key}; run autoselect first")
            else:
                if saved.get("baseline") != legacy_baseline_identity(dataset, route, item["codec"], row):
                    raise ValueError(f"Baseline changed for {key}; run autoselect to validate and supplement")
                if saved.get("preprocessing") != preprocessing(item["config"]):
                    if saved.get("preprocessing") != preprocessing(item["config"], legacy=True):
                        raise ValueError(f"Preprocessing changed for {key}; run autoselect first")
