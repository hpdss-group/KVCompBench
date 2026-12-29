"""Offline interactive AutoSelection report."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compression_framework"))
import argparse
import configparser
import csv
import json
from preprocessing_configs import CONFIGS


_ERROR_RULES = (
    ("Page geometry differs", "数据页几何与基线不一致，无法对齐比较"),
    ("NoneType", "内部接口不兼容"),
    ("not callable", "内部接口不兼容"),
    ("not supported", "该组合不受支持"),
    ("unsupported", "该组合不受支持"),
    ("No module named", "运行依赖缺失"),
    ("out of memory", "显存不足"),
    ("CUDA", "GPU 运行环境异常"),
    ("timed out", "测量超时"),
)

DTYPE_NAMES = {"bf16": "BF16", "fp8_e4m3fn": "FP8 E4M3", "fp8_e5m2": "FP8 E5M2"}


def friendly_error(raw):
    """Map raw exception text to a short reader-facing reason."""
    text = str(raw or "测量失败").strip()
    for key, label in _ERROR_RULES:
        if key in text:
            return label
    return text if len(text) <= 60 else "测量失败"


def display_labels(dataset, dtype):
    """Return the reader-facing model and storage-format labels."""
    return '', DTYPE_NAMES.get(str(dtype or "").lower(), str(dtype or "").upper())


def installation_metadata(installation):
    """Keep software versions portable; binary inventories remain in job files."""
    result = {key: installation[key] for key in
              ('package', 'revision', 'status', 'compiler_versions', 'build_configuration',
               'manifest_sha256', 'recipe_sha256') if key in installation}
    result['distributions'] = {name: value.get('version') if isinstance(value, dict) else value
                               for name, value in installation.get('distributions', {}).items()}
    return result


def input_information(metadata):
    """Extract explicit input fields and their locations; never infer from names."""
    aliases = {'display_name': ('display_name', 'dataset_name'),
               'model': ('model', 'model_name', 'model_id'),
               'description': ('description',),
               'source': ('source', 'source_dataset', 'source_run')}
    fields = {key: [] for key in aliases}

    def visit(value, path):
        if isinstance(value, dict):
            for key, item in value.items():
                location = path+'.'+key
                for field, names in aliases.items():
                    if key in names and isinstance(item, str) and item.strip():
                        fields[field].append(dict(value=item, path=location))
                visit(item, location)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, path+'['+str(index)+']')
    visit(metadata, 'input_metadata')
    return fields


def dataset_catalog(baseline, rows):
    """Describe each input dataset from its result rows, job records and settings.

    Measured page geometry comes from result.csv; configured values come from the
    baseline settings and are kept for tooltips so both stay visible.
    """
    settings = configparser.ConfigParser(interpolation=None);settings.optionxform=str
    path = Path(baseline) / "settings-run.ini"
    if path.is_file():
        with path.open(encoding="utf-8-sig") as handle:
            settings.read_file(handle)
    from baseline_config import job_path
    catalog = {}
    for (dataset, route, codec), row in rows.items():
        entry = catalog.setdefault(dataset, dict(
            id=dataset, pages=int(row["blocks"]), block_bytes=int(row["block_bytes"]),
            bytes=0, page_tokens=str(row.get("page_tokens", "") or ""),
            storage_dtype=row.get("storage_dtype", ""), layout=row.get("layout", ""),
            page_format=row.get("page_format", ""),
            quantization_origin=row.get("quantization_origin", "") or "unspecified",
            routes=set(), fingerprints=set()))
        entry["bytes"] = max(entry["bytes"], int(row.get("raw_bytes") or 0))
        entry["routes"].add(route)
        entry["fingerprints"].add(row.get("job_fingerprint", ""))
    seen = {}
    for dataset, entry in catalog.items():
        from input_collection import dataset_id
        filename = next((f for f in settings["benchmark_datasets"] if dataset_id(f) == dataset), dataset + ".pt") if settings.has_section("benchmark_datasets") else dataset + ".pt"
        section = "dataset:" + filename
        has_section = settings.has_section(section)
        entry["model"], entry["dtype_label"] = display_labels(dataset, entry["storage_dtype"])
        entry["axes"] = settings.get(section, "axes", fallback="") if has_section else ""
        entry["kv_semantics"] = settings.get(section, "kv_semantics", fallback="") if has_section else ""
        entry["layout_config"] = settings.get(section, "layout", fallback="") if has_section else ""
        entry["page_tokens_config"] = settings.get(section, "page_tokens", fallback="") if has_section else ""
        entry["sha256"] = ""
        for fingerprint in entry["fingerprints"]:
            if not fingerprint:
                continue
            if fingerprint not in seen:
                try:
                    record = json.loads(job_path(Path(baseline).resolve(), fingerprint).read_text(encoding="utf-8"))
                    seen[fingerprint] = record
                except Exception:
                    seen[fingerprint] = {}
            if seen[fingerprint]:
                record = seen[fingerprint]
                entry["sha256"] = record.get('input_sha256', '')
                entry['shape'] = record.get('shape', [])
                entry['input_metadata'] = record.get('dataset_metadata', {})
                entry['input_file'] = record.get('dataset', dataset+'.pt')
                entry['measurement_environment'] = record.get('environment', {})
                resolved_layout = record.get('layout', {})
                entry['axes'] = resolved_layout.get('axes', entry['axes'])
                entry['kv_semantics'] = resolved_layout.get('kv_semantics', entry['kv_semantics'])
                metadata = entry['input_metadata']
                records = metadata.get('records', metadata.get('tensor_records', []))
                entry['record_count'] = metadata.get('bundle_records', len(records))
                entry['original_dtypes'] = sorted({str(r['dtype']) for r in records if 'dtype' in r})
                if entry['original_dtypes']:
                    entry['dtype_label'] = ', '.join(entry['original_dtypes'])
                break
        entry['input_collection'] = entry.get('input_metadata', {}).get('input_collection', {})
        environments = []
        for fingerprint in sorted(entry['fingerprints']):
            if not fingerprint:
                continue
            try:
                job = json.loads(job_path(Path(baseline).resolve(), fingerprint).read_text(encoding='utf-8'))
            except (OSError, ValueError):
                continue
            environment = job.get('environment', {})
            measured = dict(codec=job.get('codec', ''), environment=environment,
                            installation=installation_metadata(job.get('installation', {})))
            if environment and measured not in environments:
                environments.append(measured)
        entry['measurement_environments'] = environments
        information = input_information({k:v for k,v in entry.get('input_metadata', {}).items() if k != 'input_collection'})
        entry['input_information'] = information
        for key, candidates in information.items():
            values = sorted({item['value'] for item in candidates})
            entry[key] = values[0] if len(values) == 1 else ''
        entry["routes"] = sorted(entry["routes"])
        del entry["fingerprints"]
    return [catalog[key] for key in sorted(catalog)]


def render(baseline, run_dir, out, encode_weight=.5, raw_only=False):
    """Export unified results.json for the shared benchmark viewer."""
    if not 0 <= encode_weight <= 1:
        raise ValueError("Invalid encode weight")
    baseline, out = Path(baseline).resolve(), Path(out)
    def rate(enc, dec):
        return 1 / (encode_weight / enc + (1-encode_weight) / dec)
    tables = []
    if run_dir is not None:
        run_dir = Path(run_dir).resolve()
        from cell_identity import check_report
        check_report(run_dir, baseline)
        with (baseline/"result.csv").open(encoding="utf-8-sig",newline="") as handle:
            baseline_datasets = {row["dataset"] for row in csv.DictReader(handle)}
        tables = [path for path in sorted(run_dir.glob("*/*/table.json"))
                  if path.parent.name in baseline_datasets]
    native = {}
    with (baseline/"result.csv").open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            if row["validation_only"]=="False" and row["blocks"]==row["verified_blocks"]:
                native[row["dataset"],row["execution_path"],row["codec"]]=row
    groups = []
    measurements = []
    for file in tables:
        route,dataset=file.parent.parent.name,file.parent.name
        table=json.loads(file.read_text(encoding="utf-8"))
        measurements.extend(dict(m, dataset=dataset, route=route) for m in table["measurements"])
        points=[]
        for (ds,path,codec),row in native.items():
            if (ds,path)!=(dataset,route):continue
            enc,dec=float(row["encode_mib_s"]),float(row["decode_mib_s"])
            points.append(dict(codec=codec,config="native",scope="full",cr=float(row["compression_ratio"]),tp=rate(enc,dec),enc=enc,dec=dec))
        for m in table["measurements"]:
            base=native.get((dataset,route,m["codec"]))
            if not m.get("verify") or base is None:continue
            enc,dec=m["enc"],m["dec"]
            points.append(dict(codec=m["codec"],config=m["config"],scope=m["scope"],cr=m["cr"],tp=rate(enc,dec),enc=enc,dec=dec,
                               gain=m["cr"]/float(base["compression_ratio"])))
            if m.get("workload_bytes"):
                points[-1].update({k: v for k, v in m.items()
                                   if k.startswith("workload_") and k != "workload_runs"})
        experiment=file.parent/'experiment.json'
        base=json.loads(experiment.read_text(encoding="utf-8")).get("base",[]) if experiment.exists() else []
        groups.append(dict(dataset=dataset,route=route,points=points,base=base,
                           failures=[dict(codec=m["codec"],config=m["config"],scope=m["scope"],error=friendly_error(m.get("error","测量失败"))) for m in table["measurements"] if not m.get("verify")],
                           omissions={k: friendly_error(v) for k, v in table.get("omissions", {}).items()}))
    measured = {(g["dataset"], g["route"]) for g in groups}
    for dataset, route in sorted({(ds, route) for ds, route, codec in native} - measured):
        points = []
        for (ds, path, codec), row in native.items():
            if (ds, path) != (dataset, route):
                continue
            enc, dec = float(row["encode_mib_s"]), float(row["decode_mib_s"])
            points.append(dict(codec=codec, config="native", scope="full",
                               cr=float(row["compression_ratio"]), tp=rate(enc, dec),
                               enc=enc, dec=dec))
        groups.append(dict(dataset=dataset, route=route, points=points))
    for group in groups:
        for point in group["points"]:
            if point['config'] == 'native':
                row = native[group['dataset'], group['route'], point['codec']]
                point.update(measured_pages=int(row.get('verified_blocks') or 0),
                             measured_bytes=int(row.get('raw_bytes') or 0),
                             calibration_pages=int(row.get('lc_calibration_pages') or 0))
                if row.get("workload_bytes"):
                    point.update(workload_bytes=int(row["workload_bytes"]),
                                 workload_frames=int(row["workload_frames"]),
                                 workload_batches=int(row["workload_batches"]),
                                 workload_reuse=float(row["workload_reuse"]),
                                 workload_framing=row["workload_framing"],
                                 native_enc=float(row["native_encode_mib_s"]) * 1048576 / 1e9,
                                 native_dec=float(row["native_decode_mib_s"]) * 1048576 / 1e9)
            for key in ("tp", "enc", "dec"):
                point[key] *= 1048576 / 1e9
    out.mkdir(parents=True,exist_ok=True)
    with (baseline/'result.csv').open(encoding='utf-8-sig',newline='') as handle:
        native_records=list(csv.DictReader(handle))
    catalog_rows = {(r['dataset'], r['execution_path'], r['codec']): r for r in native_records}
    artifact=dict(schema='kvcompbench.results.v1', mode='raw' if raw_only else 'preprocessing',
                  encode_weight=encode_weight, groups=groups,
                  configs=[] if raw_only else list(CONFIGS), datasets=dataset_catalog(baseline,catalog_rows),
                  details={}, raw_only=raw_only, native_records=native_records,
                  tables=[dict(route=f.parent.parent.name,dataset=f.parent.name,
                               **json.loads(f.read_text(encoding='utf-8'))) for f in tables])
    for name,key,fallback in (('unavailable_codecs.json','native_omissions',{}),
                              ('capabilities.json','capabilities',[])):
        path=baseline/name
        artifact[key]=json.loads(path.read_text(encoding='utf-8')) if path.is_file() else fallback
    from input_collection import apply_manifest
    apply_manifest(artifact, baseline)
    if out.resolve() != baseline.resolve():
        apply_manifest(artifact, out)
    (out/'results.json').write_text(json.dumps(artifact,ensure_ascii=False,indent=2),encoding='utf-8')
    filename = out / "results.json"
    print("WROTE", filename, "groups", len(groups), "raw_only", raw_only)
    return filename


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "output")
    parser.add_argument("--encode-weight", type=float, default=.5)
    parser.add_argument("--raw-only", action="store_true",
                        help="Export the native benchmark from result.csv without preprocessing tables")
    args = parser.parse_args()
    if not 0 <= args.encode_weight <= 1:
        parser.error("Invalid encode weight")
    run_dir = args.run_dir
    if run_dir is None and not args.raw_only:
        run_dir = Path("run")
    render(args.baseline, run_dir, args.out, args.encode_weight, args.raw_only)


if __name__=="__main__":
    main()
