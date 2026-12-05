# Lossless Compression of Scaled FP8 KV Caches: What Actually Helps?

**4 December 2026 · RTX 5090 · Qwen and DeepSeek exports**

Lossless compression can reduce an FP8 KV cache further, but a useful configuration must save bytes without imposing unacceptable encoding and decoding costs. Three questions determine the choice: how much space the stored FP8 record saves, what reversible preprocessing adds to the same codec, and how much throughput that gain costs.

## Main findings

- Native Zstd-3 saves about 13–28% of stored bytes across the four scaled-FP8 exports. Native LZ4 and Snappy slightly expand all four.
- Among 118 matched full-input CPU-GPU pairs, 41 improve compression. Only 4 also improve an equal-weight encoding/decoding rate proxy in the recorded timings; those observations are not controlled speedup estimates.
- The largest preprocessing gains occur on the LC tuple codec with bitplanes. Even after those gains, its absolute ratios remain below native Zstd-3, and its recorded GPU decode rate falls to less than 1% of the native LC rate.

## What is measured?

FP8 records contain quantized data and FP32 scales. Byte-exact compression preserves that stored representation; the preceding BF16-to-FP8 quantization has a separate accuracy cost.

- **Quantization origin:** `requantized_bf16`
- **Storage format:** `data+fp32-scale-v1`

| Model / format | Tokens per page | Configured block bytes |
| --- | ---: | ---: |
| DeepSeek BF16 | 128 | 131072 |
| DeepSeek FP8 E4M3FN / E5M2 | 176 | 90816 |
| Qwen BF16 | 32 | 131072 |
| Qwen FP8 E4M3FN / E5M2 | 43 | 90816 |

Tail pages may be shorter than the configured block size. Compression ratio is original stored bytes divided by compressed bytes; FP8 original bytes include scales. Storage savings equal one minus the reciprocal of that ratio. Serving descriptors and transport overhead are outside this accounting.

## 1. How much space remains after FP8 quantization?

![Native scaled-FP8 storage savings](figures-current-20261204/scaled_fp8_savings.svg)

*Figure 1. Complete source-component CPU-GPU baselines. All codecs use their recorded frame contracts; negative savings indicate expansion.*

| Model / format | Native Zstd-3 ratio | Storage saved | CPU encode MiB/s | GPU decode MiB/s |
| --- | ---: | ---: | ---: | ---: |
| Qwen E4M3FN | 1.1550× | 13.42% | 478.2 | 74,190.8 |
| Qwen E5M2 | 1.3245× | 24.50% | 511.1 | 73,186.1 |
| DeepSeek E4M3FN | 1.1920× | 16.10% | 493.3 | 27,664.6 |
| DeepSeek E5M2 | 1.3921× | 28.17% | 503.3 | 26,839.3 |

E5M2 is more compressible than E4M3FN in both exports. This is an observation about these stored representations, not evidence that one format provides a better accuracy–storage tradeoff. That decision also requires quantization-error and serving-quality evaluation.

LZ4 and Snappy provide high codec decode rates but do not reduce storage here. Zstd levels 1 and 3 have very similar ratios. Raising the level to 9 adds little space reduction on most sources while changing encoding and decoding rates. Compression ratio alone therefore provides an incomplete basis for selecting a level.

## 2. What does preprocessing add to the same codec?

A paired comparison keeps the dataset, CPU-GPU execution route, codec and total original byte count fixed. The transformed side must be a verified full-input result measured in its recorded AutoSelection round; sampled cells and missing full measurements are excluded. The raw ratio recorded in each transformed cell is checked against the corresponding native baseline. Matching byte totals alone does not establish identical per-frame work or scheduling.

Additional savings are reported as percentage points of original stored bytes: `100 × (1/native_ratio − 1/transformed_ratio)`. This differs from percentage growth in the compression ratio.

![Paired storage and recorded codec-rate changes](figures-current-20261204/scaled_fp8_tradeoff.svg)

*Figure 2. Each point is a measured transform/codec pair compared with that codec’s native baseline. Positive vertical values save more space. Horizontal values above one improve the recorded equal-weight codec-rate proxy. Missing full candidates are excluded, not scored as failures.*

The largest additional savings within each source’s measured subset all use bitplanes with `lc-tupl4-rre-clog-cpu-gpu`:

| Model / format | Native LC ratio | Bitplanes + LC ratio | Additional savings, pp | Native Zstd-3 ratio |
| --- | ---: | ---: | ---: | ---: |
| Qwen E4M3FN | 1.0036× | 1.0761× | 6.71 | 1.1550× |
| Qwen E5M2 | 1.0025× | 1.2064× | 16.86 | 1.3245× |
| DeepSeek E4M3FN | 0.9997× | 1.0652× | 6.15 | 1.1920× |
| DeepSeek E5M2 | 0.9997× | 1.1870× | 15.79 | 1.3921× |

The distinction between relative improvement and absolute performance matters. A transform can markedly improve a weak native codec without beating a stronger native codec. All four transformed LC ratios above remain below native Zstd-3. These candidates are therefore evidence of a transform effect on compression, not evidence that they are the best storage configurations.

## 3. Is the extra compression worth the timing cost?

![Timing cost of the largest matched storage gains](figures-current-20261204/scaled_fp8_autoselection.svg)

*Figure 3. Recorded transform-pipeline encode and decode rates divided by the corresponding native LC rates. A value of one means equal recorded throughput. The same candidates appear in the preceding table.*

For these four candidates, recorded CPU encoding falls to roughly 17–20% of the native LC rate, while GPU decoding falls below 1%. The large extra storage gains therefore come with a substantial recorded cost. They do not justify a general recommendation to enable bitplanes.

For a compact comparison, Figure 2 uses the harmonic mean `2 / (1/encode + 1/decode)`: a hypothetical workload that encodes and decodes the same uncompressed byte volume once each. It is a codec-rate proxy, not measured request throughput. Different encode/decode frequencies require different weights.

Native codec-call timings and transformed pipeline timings come from separate runs. The transformed pipeline includes preprocessing and inverse-transform work; raw GPU codec-call timing does not. Scheduling, batching and runtime conditions can also differ. Consequently, the timing ratios describe the recorded configurations and cannot isolate the transform’s causal overhead. In particular, the few upper-right points require matched reruns before making a speedup claim.

## Choosing a configuration

Start with a native codec that reduces the stored bytes. Then compare preprocessing against that same codec, inspecting absolute ratio, additional saved bytes, CPU cost and GPU cost separately. A configuration that improves only a weak baseline should also be compared with stronger native alternatives.

For the tested exports, native Zstd is a useful reference point. Preprocessing deserves consideration where its incremental storage benefit meets a concrete storage or bandwidth budget and its full pipeline cost is acceptable. No universally optimal configuration follows from these measurements.

## Coverage, limitations and reproducibility

The pair analysis covers four scaled-FP8 sources on the CPU-GPU route. It does not rank BF16, CPU-CPU or GPU-GPU configurations. AutoSelection adaptively selects full candidates, so the measured subset is not exhaustive and counts are not independent request samples. Unsupported routes and page-contract mismatches remain explicit [omissions](omissions.json).

These exports do not establish cross-request generalization. Codec rates exclude the complete storage, transfer and serving pipeline; they do not establish LMCache, GDS or RDMA end-to-end speedups. An independent-request evaluation and controlled paired timing runs are needed to validate deployment choices.

The accompanying `analysis.json` contains all paired values, selected examples and source SHA-256 hashes. `plot.py` regenerates the three figures with NumPy and Matplotlib. Source tables are tracked under `benchmark/output/raw/full/` and `benchmark/output/auto/full/run/`.

AutoSelection and the raw-codec evaluation code are open source at [KVCompBench](https://github.com/hpdss-group/KVCompBench).
