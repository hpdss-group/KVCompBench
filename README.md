# KVCompBench

**Lossless compression benchmarking and configuration selection for LLM KV caches**

[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Interactive report](https://img.shields.io/badge/report-interactive-green.svg)](https://hpdss-group.github.io/KVCompBench/)

Compressing the KV cache is one of the most effective ways to cut the memory footprint and data-movement cost of LLM serving. Most widely used approaches quantize the cache and accept some loss of accuracy. KVCompBench studies the complementary, lossless route: codecs that reconstruct every byte exactly, carry no accuracy risk, and stack on top of quantized caches. It benchmarks user-supplied KV caches and tensor states under consistent frame boundaries, correctness checks, and timing rules. BF16 and scaled FP8 support semantic KV paging; other numeric tensor collections can use byte-oriented raw measurements.

## Key findings

- **Preprocessing matters as much as the codec.** Earlier experiments observed effective-throughput improvements of up to 34% and regressions exceeding 10%; these are historical observations, not guarantees for new inputs. AutoSelection searches codec and preprocessing combinations jointly and reports the Pareto frontier.
- **Lossless stacks on quantization.** Scaled FP8 E4M3FN/E5M2 caches (data and scales together) still compress losslessly with byte-exact reconstruction, so lossless compression composes with quantization instead of competing with it.
- **Every reported number is verified.** Each measured page is decompressed and checked byte for byte; unverified results are never reported.

## What KVCompBench covers

- **Data:** user-provided PyTorch, NumPy, Safetensors, raw bundles and byte streams, including nested K/V and heterogeneous states. See the exact compatibility boundaries in [input formats](benchmark/DATASETS.md).
- **Codecs:** 20+ CPU and GPU codecs, including Zstd, LZ4, Snappy, ZipNN, nvCOMP, and LC, combined with 17 reversible preprocessing configurations.
- **Metrics:** compression ratio and encode/decode throughput, with byte-exact verification of every measured page.
- **AutoSelection:** adaptive preprocessing search with Pareto-frontier and knee-point analysis.

Detailed documentation: [installation management](benchmark/compression_framework/INSTALLATION.md), [measurement caching](benchmark/compression_framework/MEASUREMENT_CACHE.md), [codec plugins](benchmark/compression_framework/PLUGINS.md), and [AutoSelection usage](benchmark/autoselection/README.md).


## Installation and quick start

A fresh clone does not require a preinstalled PyTorch, NumPy, Conda environment, or CUDA toolkit. The bootstrap uses the system Python only to create a project-local environment. It detects an NVIDIA driver on Linux x86-64 and otherwise creates a CPU environment. It does not modify the system Python or an existing Conda installation.

```bash
git clone --branch KVCompBench-lossless https://github.com/AF936/KVCompBench.git
cd KVCompBench
python3 scripts/setup_environment.py --plan
python3 scripts/setup_environment.py
```

Use `python` instead of `python3` on Windows. The CUDA preset installs the codec packages used by the published RTX 5090 result. Linux CPU installations include the packages that can be built without CUDA-only codecs; Windows and macOS use the portable core by default. The `core`, `cpu`, `rtx5090`, and `full` presets can be selected explicitly. To reproduce the published RTX 5090 package set, use:

```bash
python3 scripts/setup_environment.py --profile cuda13 --preset rtx5090
```

The node 3060 reference environment is recorded in [reference environment](benchmark/environments/rtx5090-3060-cuda13.json). The managed installer pins PyTorch 2.9.1 and NumPy 2.2.6 and records the resolved packages and compiler versions. Driver installation remains a host prerequisite. Detailed options and platform boundaries are documented in [installation management](benchmark/compression_framework/INSTALLATION.md).

Place inputs under `benchmark/input/<dataset-name>/`. An optional `README.md` in the same directory can describe the model, source data, capture procedure, software, hardware, device, and collection time. Copy `benchmark/settings.example.txt` to `benchmark/settings.txt`. When the dataset list is empty, supported inputs are discovered automatically. Common tensor fields, nested K/V values, mixed states, NumPy arrays, Safetensors files, and raw bundles do not need to be rewritten to a single `data` field. Inputs with axis metadata use semantic KV paging; other tensor collections can use byte-oriented raw measurements. See [input formats](benchmark/DATASETS.md) for configuration examples and compatibility limits.

```bash
python3 kvbench.py benchmark --mode raw --settings benchmark/settings.txt --cpu-only --validate-only
python3 kvbench.py benchmark --mode raw --settings benchmark/settings.txt --cpu-only
```

`--mode raw` measures native codecs only. `--mode preprocessing` first performs the same native measurements, then searches and measures reversible preprocessing configurations. The benchmark mode can also be set in `[benchmark]`; command-line values take precedence. Preprocessing parameters are configured in `[preprocessing]`, and execution resources in `[scheduler]`. Raw bundles support raw mode only.

```bash
python3 kvbench.py benchmark --mode preprocessing --settings benchmark/settings.txt
python3 kvbench.py benchmark --mode raw --settings benchmark/settings.txt --plan
```

Use `--output benchmark/output/my-run` to isolate an experiment; the default is `benchmark/output/latest`. Each output directory contains a unified `results.json`, internal native measurements, and optional preprocessing search state. Open `results.json` in the online report viewer. Benchmark runs do not generate `index.html`. Both modes emit the same result schema. Native measurements resume by fingerprint, while preprocessing resumes existing rounds with `round_mode = resume`; a new search starts with `new`.

The legacy `run`, `autoselect`, and `cli` entry points have been removed.

## Public KV Cache Datasets

**[Browse and download datasets on Hugging Face](https://huggingface.co/datasets/AF936/KVCompBench-KV/tree/main)**

**[Browse and download datasets on HF-Mirror](https://hf-mirror.com/datasets/AF936/KVCompBench-KV/tree/main)**

### Available Datasets

| Collection | KV representation | Files | Size |
|---|---|---:|---:|
| [KVCompBench-input](https://huggingface.co/datasets/AF936/KVCompBench-KV/tree/main/KVCompBench-input) · Qwen3-32B and DeepSeek-V4-Flash | BF16 and scaled FP8 (E4M3FN, E5M2) | 6 | 4.38 GiB |
| [SCNet-DCU](https://huggingface.co/datasets/AF936/KVCompBench-KV/tree/main/SCNet-DCU-full-attention-KV-cache) · four Qwen3.8, three GLM-5.3-Flash, two DeepSeek V4.1 Flash and one Hy4 configuration | Dense BF16, BF16 MLA latents and native KV snapshots | 200 | 487.16 GiB |

The original inputs come from SQuAD. Each of the ten SCNet-DCU configurations includes 20 samples spanning WildChat, LiveCodeBench, and two LongBench-v2 tasks (single-document QA and code repository understanding).

**SCNet-DCU downloads.** Use the same commands for Qwen3.8, GLM-5.3-Flash, Hy4 and DeepSeek V4.1 Flash. Select the entire collection, a model directory or a single file. Directory downloads include the relevant READMEs and manifest. A file selection downloads only that file.

If an earlier release left outdated metadata in your input directory, review the reported differences before using `--force`. This replaces mismatched files in the selection after verification and reuses files that already match.

### Quick Start

From the KVCompBench repository root on the `KVCompBench-lossless` branch, download both BF16 tensors (2.16 GiB) and their documentation, license and manifest. Running a benchmark only reads local inputs.

```bash
python3 kvbench.py data download
```

### Downloading from Mainland China

If Hugging Face is inaccessible from your network, use the `--mirror` flag to download from [HF-Mirror](https://hf-mirror.com/).

```bash
# Download the default BF16 tensors via HF-Mirror
python3 kvbench.py data download --mirror

# Download a specific file via HF-Mirror
python3 kvbench.py data download --mirror \
  --hf-path KVCompBench-input/common_qwen_fp8_e4m3fn.pt
```

The `--mirror` flag can be combined with all existing download options. Both endpoints use the same pinned dataset revision and SHA-256 checksums.

HF-Mirror is a third-party service. Availability may vary by network.

### Browse Available Files

Copy a repository-relative path from the listing. A directory selects its contents and accompanying metadata. A file selects only that file.

```bash
python3 kvbench.py data list
python3 kvbench.py data list --hf-path KVCompBench-input
python3 kvbench.py data list --hf-path SCNet-DCU-full-attention-KV-cache
python3 kvbench.py data list --hf-path SCNet-DCU-full-attention-KV-cache/Qwen3.8-27B
```

### Download a Complete Dataset

Choose one command. **The full SCNet-DCU collection requires 487.16 GiB.** To change the destination, append `--output /path/to/input`.

```bash
# Original BF16 and FP8 tensors (4.38 GiB)
python3 kvbench.py data download --hf-path KVCompBench-input

# All 200 samples across ten DeepSeek, GLM, Hy4 and Qwen configurations (487.16 GiB)
python3 kvbench.py data download --hf-path SCNet-DCU-full-attention-KV-cache

# Hy4 BF16 MLA cache (20 samples, 111.94 GiB)
python3 kvbench.py data download --hf-path SCNet-DCU-full-attention-KV-cache/Hy4-Channel-INT4-w4a8
```

### Download a Specific Model

```bash
# All 20 samples (82.75 GiB)
python3 kvbench.py data download --hf-path SCNet-DCU-full-attention-KV-cache/Qwen3.8-27B
```

### Download a Single File

```bash
python3 kvbench.py data download --hf-path KVCompBench-input/common_qwen_bf16.pt
python3 kvbench.py data download --hf-path KVCompBench-input/common_qwen_fp8_e4m3fn.pt
# One SCNet-DCU sample (87 MiB)
python3 kvbench.py data download --hf-path SCNet-DCU-full-attention-KV-cache/Qwen3.8-27B/Qwen3.8-27B-WildChat-4.8M-CHAT-01.pt
```

### Manual Download

Open the [file browser](https://huggingface.co/datasets/AF936/KVCompBench-KV/tree/main), select a model or dataset and download the desired `.pt` files. Place them under `benchmark/input/`. For files in the pinned release, keep original tensors directly in that directory and preserve the full SCNet-DCU relative path. The CLI pins a specific revision, so files on the website may be newer.

### Verify Downloaded Files

Use the same selection and output directory as the download. Verification checks sizes and SHA-256 offline. Directory checks include metadata. Use a file path to check a manually downloaded tensor alone.

```bash
python3 kvbench.py data verify
python3 kvbench.py data verify --hf-path KVCompBench-input
python3 kvbench.py data verify --hf-path SCNet-DCU-full-attention-KV-cache/Qwen3.8-27B
python3 kvbench.py data verify --hf-path KVCompBench-input/common_qwen_fp8_e4m3fn.pt
```

### Using Your Own Data

Place your own inputs in `benchmark/input/<dataset-name>/`. Leave `[benchmark_datasets]` empty to discover supported files recursively, or list only the files you want to benchmark.


## Experiment metadata

An optional UTF-8 `manifest.csv` supplies comparison labels for the report filters. You can add or correct labels after benchmarking without rerunning compression. Choose the stage that fits your workflow.

| Location | When labels take effect | Matching path |
| --- | --- | --- |
| [Input](benchmark/input/README.md) `benchmark/input/<collection>/manifest.csv` | When the benchmark snapshots the input collection | Relative to the configured input root or the collection |
| [Output](benchmark/output/README.md) `benchmark/output/<experiment>/manifest.csv` | When exporting the report, first from the baseline directory and then from the output directory | Full relative input path recorded in the results |
| [Show](show/README.md) `show/<experiment>/manifest.csv` | When building the site alongside `results.json` | Full relative input path recorded in the results |

For example, an input manifest inside `benchmark/input/run/` can use `BF16/qwen.pt`. For output and publication, keep the `run/` prefix as recorded in `input_file`. Never use absolute paths or duplicate keys.

```csv
input_file,model,category,sample_id,precision,quantization,component,platform
run/BF16/qwen.pt,Qwen,CHAT,01,BF16,Native,KV,RTX5090 Server
run/online/qwen.pt,Qwen,CHAT,01,E4M3,Online,KV,RTX5090 Server
run/offline/e4/qwen.pt,Qwen,CHAT,01,E4M3,Offline,KV,RTX5090 Server
run/offline/e5/qwen.pt,Qwen,CHAT,01,E5M2,Offline,KV,RTX5090 Server
```

| Column | Meaning |
| --- | --- |
| `input_file` | Unique relative path. The Python reader also accepts `path`. |
| `model` | Model name, including the variant when relevant |
| `category`, `dataset` | Task group (CHAT, CODE, DOC, REPO) and optional full dataset name |
| `sample_id` | Sample identifier within the group. Preserve leading zeros. |
| `precision` | Component representation such as BF16, E4M3, E5M2 or RAW_BYTES. RAW denotes a preprocessing mode. |
| `quantization` | Run method such as Native, Online, Offline or Offline RoPE |
| `component` | Cache component such as KV, mla_rope or c1_kv |
| `platform` | Optional benchmark machine label, e.g. RTX5090 Server, Personal PC or SCNet. Leave blank for shared inputs and set it per experiment in output or show. |

The reader also accepts the inventory fields `sample` and `encoding`. Later stages override matching labels with nonempty fields only. Labels do not change measurements. Adding a CSV beside an existing JSON does not rewrite it. To inspect changes immediately, select both files in **Local results**. For publication, rebuild the site with both files in the same experiment directory.

See the [complete experiments manifest](show/experiments/manifest.csv) for multi-component examples.

## Results viewer

The static viewer provides two ways to load results:

- **Published experiments** lists reports committed under `show/`. Select a published report and choose **Open report** to view it. **Use in Local results** copies only the currently selected published report, unchanged, into the local collection; it does not combine other published experiments.
- **Local results** accepts one or more `results.json` files through the file picker or drag and drop. Reports imported or copied here remain in the browser and are never uploaded to the repository or public site.

To compare reports, select them with the checkboxes and choose **Merge selected**. A single selected report opens unchanged. Two or more selected reports are combined into one view, and source labels preserve the origin of every input. **Select all** and **Clear selection** update the comparison set. Merge selection is independent of **Use in Local results**, so reports can be imported, copied, and combined in any order.

Local results are limited to the current browser session. Use **Clear** to remove them, or refresh the page; a refresh clears every imported and copied report. Charts use only complete, verified measurements. The weighted throughput uses the experiment's `encode_weight`; internal CSV files and separate table exports are not accepted.

### Compression ratio and throughput

Each point represents a codec for the selected input and execution path. Higher values on both axes are better. The Pareto line connects points where no other codec improves one metric without sacrificing the other. The shaded region marks values above both the geometric mean throughput and the median compression ratio of the visible points.

Let $B$ and $C$ denote original and compressed bytes. With encode and decode times in seconds, both rates use the original byte count and decimal GB/s.

$$
R = \frac{B}{C}, \qquad E = \frac{B}{10^9 t_{\mathrm{enc}}}, \qquad D = \frac{B}{10^9 t_{\mathrm{dec}}}
$$

$$
T = \left(\frac{\alpha}{E} + \frac{1-\alpha}{D}\right)^{-1}
$$

The horizontal axis shows weighted throughput $T$ on a logarithmic scale. The core experiments use an encode weight of $\alpha = 0.5$, giving the harmonic mean of the two rates. The vertical axis shows compression ratio $R$. **Measurements** uses the same four metrics. For merged components, sum byte counts and assume serial processing when combining times.

### Offline FP8 quality and storage

For the selected sample, the left chart compares E4M3 and E5M2 across models. Let $x_i$ be an original BF16 value and $y_i$ its reconstruction after offline FP8 quantization and dequantization.

$$
\mathrm{SQNR} = 10 \log_{10}\left(\frac{\sum_i x_i^2}{\sum_i (x_i-y_i)^2}\right)\quad\mathrm{dB}
$$

Higher SQNR means less reconstruction error over the quantized values. It does not measure downstream model accuracy.

The right chart shows compressed storage per token for the selected model. For each format $f$, divide total compressed bytes by the token count. Storage includes scales and, for Hy4, the unchanged BF16 RoPE component.

$$
S_f = \frac{C_f}{N_f}, \qquad \mathrm{Savings} = \left(1-\frac{S_{\mathrm{FP8}}}{S_{\mathrm{BF16}}}\right) \times 100\%
$$

Shorter bars mean fewer bytes per token. Each percentage uses BF16 compressed with the same codec on the same model and sample as its baseline. For example, 45% savings means FP8 uses 55% of that baseline. The chart uses GPU-GPU for nvCOMP ANS and CPU-CPU for the other codecs.

## Publishing an experiment

Copy a completed `benchmark/output/<experiment>/results.json` to `show/<experiment>/results.json`. A push to `KVCompBench-lossless` triggers the `Publish report website` workflow, which rebuilds the showcase index and deploys the site. The first result is selected by default, so a separate catalog edit is not required. See [show/README.md](show/README.md) for details.

Each result records the measurement machine's CPU/GPU, operating system, Python, PyTorch, NumPy, CUDA, and codec installation metadata. These fields are displayed with the input source information. Historical results that do not contain environment metadata remain empty rather than being filled from the current machine. Reports retain the Pareto plot, measurement tables, and lookup tables.

Each result also preserves the input dataset name, source, dtype, shape, page geometry, SHA-256, and raw-bundle record metadata. Charts and dataset descriptions use the same self-contained result file and do not require access to the original input.

## Repository layout

- `benchmark/input/`, `benchmark/output/`: local inputs and benchmark outputs.
- `benchmark/compression_framework/`: measurement, scheduling, result assembly, and codec runtime framework.
- `benchmark/compressors/`: codec adapters and pinned installation manifests.
- `benchmark/autoselection/`: preprocessing search and the shared report template.
- `viewer/`: published-showcase and local-result visualization site.
- `show/`: selected experiment results included in the published site.
- `scripts/`: bundle construction, result processing, environment setup, and publishing tools.
- `tests/`: local regression tests; commit scope is defined in [PUSH.md](PUSH.md).
- `history/`, `blog/`: historical experiment records and articles, not user input or default website content.

The legacy catalog and profile tools remain available for compatibility but are not part of the default workflow. The current workflow accepts user-provided inputs.

## Authors

- **Xinyang Liu** — lead developer and maintainer. Beijing Institute of Technology; joining the University of Chinese Academy of Sciences as a Ph.D. student.
- **Zedong Liu** — Institute of Computing Technology, Chinese Academy of Sciences.
- **Xinyang Ma** — Institute of Computing Technology, Chinese Academy of Sciences.
- **Dingwen Tao** — Institute of Computing Technology, Chinese Academy of Sciences.

KVCompBench is developed by the High-Performance Data Systems and Software Group (HPDSS) at the Institute of Computing Technology, Chinese Academy of Sciences.


## License

KVCompBench is released under the [BSD 3-Clause License](LICENSE).
