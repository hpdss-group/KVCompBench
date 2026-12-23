# Published results

This directory contains benchmark results selected for the public website. Private inputs belong under `benchmark/input/` or another configured input directory; complete run outputs belong under `benchmark/output/`.

Create one directory per experiment and copy only the unified result file:

```text
show/
  linear-state-raw/
    results.json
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
