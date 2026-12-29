# LC search codecs

The `lc-search` adapter uses official lossless LC-framework components pinned to commit `714da88410190662a003204d495e6443886ff748`. It searches independently for CPU-CPU, CPU-GPU, GPU-CPU and GPU-GPU. The bounded search differs from the upstream genetic search.

## Installation

```sh
python kvbench.py setup --codecs lc_search --device cuda13
python kvbench.py codecs --status --codecs lc_search
python kvbench.py doctor --codecs lc_search
```

GPU doctor requires an assigned idle GPU. Managed installation downloads checksum-pinned source and builds CPU and CUDA memory libraries. No upstream source is vendored in this plugin. Pinned CUDA compiler/CCCL/runtime packages are installed inside the selected managed environment; the system CUDA installation is not changed. CPU-only setup currently also builds the CUDA library.

## Search and measurement

Search evaluates a bounded deterministic subset of a component grammar: up to three stages by default, with bit transforms, tuple transforms or differences followed by RLE, RRE or CLOG. The raw LC frame is included as a baseline. The default budget is 64 candidates; the report records the complete evaluated set and the total grammar size. This budget does not exhaust the full LC component space.

Calibration pages are spread deterministically through each input. At most 10% of available pages, bounded by `calibration_pages`, are held out. These pages are excluded from this codec's measured pages. All other codecs retain their original page sets. Search takes bounded byte samples from the held-out pages and verifies each candidate byte for byte. It performs a warmup, then uses median encode and decode times. CPU timing uses the API-call boundary and GPU timing uses CUDA events on the benchmark stream, matching formal measurement boundaries. Allocation, transfer and frame packaging follow the existing core/page timing distinction.

The Pareto axes are compression ratio and the harmonic mean of encode/decode throughput, `2 / (1/E + 1/D)`. Both axes are normalized linearly over the nondominated front. The selected knee maximizes signed distance above the chord between front extremes; distance to the ideal point and pipeline length break ties. The report contains the rule, every candidate's metrics, the front, selected pipeline, page split and search duration.

Search is performed before encoder warmup and measured calls. The frozen pipeline, calibration hash/indices, settings, implementation, environment and search contract enter layered fingerprints. Search reports are cached under the experiment's `lc-search/` directory; resume validates the contract and reuses the frozen selection. Search time is reported separately and must not be presented as amortized codec throughput. Each selected execution path has its own calibration report and produces one measurement row.

LC frames contain their pipeline IDs and the official chunk payload. They decode without the search report. CPU and GPU implementations share this format. Internal chunks are 16 KiB and do not alter logical KV pages. GPU encoding operates on framework frames; GPU decode batches launch one official decoder per independent frame on a single stream. This adapter does not provide a fused multi-frame kernel. The memory bridge dispatches the selected components dynamically rather than compiling a new specialized binary after every search.

The generic low-level package compression API accepts an explicit frozen `metadata['lc_pipeline']`; without one it uses `BIT_2 RLE_1`. Dataset-level search is provided by the benchmark Backend, not by the low-level byte API. Doctor checks this memory interface; benchmark integration validation separately exercises search and the held-out split.

## Configuration

```ini
[lc_search]
max_stages = 3
max_candidates = 64
repeats = 5
calibration_pages = 8
sample_bytes = 65536
seed = 20261201
objective = pareto-knee
throughput = harmonic-encode-decode
knee_scale = linear
```

Set `codecs = lc-search` and `execution_paths = CPU-CPU,CPU-GPU,GPU-CPU,GPU-GPU` in `[benchmark]` with `execution_device = declared`, or `codec_set = all` with an empty `codecs` list. The HTML cells display the chosen pipeline, search duration and number of excluded calibration pages. Raw CSV and `lc-search/*.json` preserve full provenance. Search needs at least two logical pages.

Upstream: https://github.com/burtscher/LC-framework (BSD-3-Clause). The upstream license is retained in managed sources.
