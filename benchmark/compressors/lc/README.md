# Fixed LC pipelines

Three fixed lossless pipelines use official LC-framework components pinned to commit `714da88410190662a003204d495e6443886ff748`:

Each codec supports CPU-CPU, CPU-GPU, GPU-CPU and GPU-GPU.

| Codec | Pipeline |
| --- | --- |
| `lc-bit2-rle` | `BIT_2 RLE_1` |
| `lc-bit4-rle` | `BIT_4 RLE_1` |
| `lc-tupl4-rre-clog` | `TUPL4_1 RRE_1 CLOG_1` |

These entries do not search or calibrate their component pipeline and do not exclude calibration pages. The framework still performs its ordinary automatic batch-size calibration when batch sizes are set to `max`. They use every page selected by the ordinary benchmark configuration. `[lc_search]` does not affect them. Pipeline components, native artifacts and dependencies participate in layered fingerprints. CPU fallback decoding is available for the GPU entries.

```sh
python kvbench.py setup --codecs lc --device cuda13
python kvbench.py codecs --status --codecs lc
python kvbench.py doctor --codecs lc
```

GPU doctor requires an assigned idle device. The installation manifest downloads checksum-pinned upstream source and builds separate fixed-package CPU/CUDA libraries in the managed environment. It does not replace the `lc_search` package or its artifacts. No third-party source or prebuilt library is vendored in this plugin. CUDA compiler, runtime and CCCL distributions are pinned in the managed environment.

The bridge calls official LC components through a frozen component-ID sequence. It dispatches that sequence in memory; it is not a newly compiled specialized kernel for each pipeline. Internal chunks are 16 KiB, independent of logical KV pages. GPU encoding consumes framework frames, and GPU decoding invokes one official decoder per independent frame on the benchmark stream. This is not a fused multi-frame decode implementation. Preparation/transfers follow the existing codec/page timing distinction; required resets are included in codec timing.

The byte stream contains the component IDs and official chunk data. BF16 and FP8, including scale bytes and tails, are preserved byte for byte. The adapters perform no quantization. HTML and CSV identify the frozen pipeline and mode explicitly.

Upstream: https://github.com/burtscher/LC-framework (BSD-3-Clause). The license is retained in managed sources. These are independent integration adapters, not an official upstream benchmark submission.
