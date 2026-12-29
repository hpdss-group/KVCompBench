# Local benchmark inputs

This directory contains user-provided input datasets. Configure file layouts and page sizes as described in [`../DATASETS.md`](../DATASETS.md).

The directory is kept empty in the repository. Local settings may point to this directory or to another input location. Benchmark outputs are written under `../output/`; copy a selected `results.json` to `show/<experiment>/` when it should appear on the public site. Input data is never included in the website build.

## Organize inputs by collection

Place each input collection under `benchmark/input/<collection-name>/` and include a `README.md` with the tensor files:

```text
benchmark/input/my-capture/
  README.md
  short_conv.pt
  recurrent.pt
```

The README should document the model, original dataset or database, capture procedure, software environment, hardware, device, and collection time. Tensor attributes and existing metadata are extracted separately from the data file; neither source overwrites the other.

Configure each file by its path relative to the input root:

```ini
[benchmark_datasets]
my-capture/short_conv.pt = 1048576
my-capture/recurrent.pt = 1048576

[dataset:my-capture/short_conv.pt]
layout = raw_bundle

[dataset:my-capture/recurrent.pt]
layout = raw_bundle
```

The report groups files by their first-level directory. Selecting the input displays its source README, evaluated file list, and measurement metadata. Files within a collection are measured independently, and files with the same name may appear in different collections. README content is displayed as plain text; Markdown is preserved and embedded HTML or scripts are not executed.

At run time, the framework stores the README text, relative paths, SHA-256 values, source metadata, shapes, and input hashes in `results.json`. Importing or publishing the result therefore does not require access to the original input directory. Re-run the benchmark after changing an input README to refresh the result snapshot. Legacy flat inputs without a README remain supported.

## Comparison labels

The optional `platform` column identifies the machine running the benchmark. For inputs shared across machines, set it in each output or show manifest.

Place an optional UTF-8 `manifest.csv` beside the collection README before benchmarking. For `benchmark/input/run/BF16/qwen.pt`, the manifest in `run/` accepts either `BF16/qwen.pt` or `run/BF16/qwen.pt` when the input root is `benchmark/input/`. See [Experiment metadata](../../README.md#experiment-metadata) for columns and examples.
