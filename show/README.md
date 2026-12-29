# Published results

This directory contains benchmark results selected for the public website. Private inputs belong under `benchmark/input/` or another configured input directory; complete run outputs belong under `benchmark/output/`.

Create one directory per experiment and copy the unified result file and optionally its comparison manifest:

```text
show/
  linear-state-raw/
    results.json
    manifest.csv  (optional)
```

`results.json` contains both measurements and input provenance, so no separate dataset description file is required. The site build discovers experiment directories and sorts them by path. A local browser import uses the same viewer.

To choose the report that opens on startup, put its directory path relative to `show/` on one line in `show/default.txt` (for example, `Token-KV-RTX5090-preprocessing`) and rebuild the site. Use forward slashes for nested directories. This setting preserves the list order. If the file is missing, empty, or names an unpublished experiment, the viewer opens the first preprocessing report, or the first available report if none use preprocessing.

```bash
python scripts/build_report_site.py
python -m http.server 8000 --directory _site
```

Open `http://localhost:8000`. The build copies only files named `results.json` from this directory. Inputs, logs, frames, and internal caches are not published. Review the embedded source, path, and hardware information before publishing a result.

Pushing this directory to `KVCompBench-lossless` triggers the `Publish report website` workflow. After deployment, the online viewer includes the selected results; no manual catalog edit is needed.

The website also supports opening a local `results.json`. The file remains in the browser and is not uploaded or added to the public showcase.

## Adding comparison labels to existing measurements

The optional `platform` column identifies the machine running the benchmark. For inputs shared across machines, set it in each output or show manifest.

Place an optional UTF-8 `manifest.csv` beside `show/<experiment>/results.json`
and rebuild the site, or select the JSON and CSV together in Local results.
No tensors or benchmark rerun are required. The site build fails if no manifest paths match. See [Experiment metadata](../README.md#experiment-metadata) for the shared schema and matching rules. See [the experiments manifest](experiments/manifest.csv).

```csv
input_file,model,category,sample_id,precision,quantization,component,platform
run/FP8-online/Qwen/cache.pt,Qwen,CHAT,01,E4M3,Online,KV,RTX5090 Server
run/FP8-offline/Qwen/cache.pt,Qwen,CHAT,01,E4M3,Offline,KV,RTX5090 Server
```

Use the complete relative `input_file` from each JSON dataset. Duplicate keys are invalid.
Only fill fields you want to override. The optional `dataset` column carries the full source name.
Input collections also accept collection-relative `path` and the inventory fields `sample` and `encoding`.
The benchmark snapshots these labels under `input_collection.comparison`.
Report export applies baseline and then output manifests to `comparison`.
Site builds and browser imports override these fields without editing the source JSON.
Quantization describes the run. Precision describes the individual component.

In Measurements, check rows in the desired order and choose Compare selected.
Compare by uses the first checked input or the current chart input as its reference.
