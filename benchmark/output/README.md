# Local benchmark outputs

The default experiment directory is `benchmark/output/latest/`. `latest` is a normal output directory used when no output path is specified; it is not a shortcut to the most recent named run. Use `--output benchmark/output/<experiment>` to keep experiments separate and avoid mixing run state.

Each completed experiment exports a unified `results.json`. The `native/` directory stores measurements and resume state; preprocessing runs also keep their search state. Benchmark runs do not generate `index.html` or standalone heatmap files. Open `results.json` in the online report viewer to explore charts and measurement heatmaps.

The result file includes input dtype, shape, page geometry, input hashes, source metadata and collection README text, together with benchmark hardware, environment and codec versions. Viewing the report does not require the original input files.

Outputs are local and excluded from Git, apart from this README and the directory placeholder. This directory is not included in the website build. To publish a selected result, copy it to `show/<experiment>/results.json` and push the change; the website build discovers it automatically. Importing a local result in the browser does not publish it.

## Comparison labels

The optional `platform` column identifies the machine running the benchmark. For inputs shared across machines, set it in each output or show manifest.

Place an optional UTF-8 `manifest.csv` in the experiment directory before report export. Match the full relative `input_file` in the results. Export applies the baseline manifest first, then the output manifest. For an existing `results.json`, select both files in Local results to preview labels without rerunning compression. See [Experiment metadata](../../README.md#experiment-metadata) for columns and examples.
