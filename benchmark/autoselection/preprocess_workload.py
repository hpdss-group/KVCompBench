"""Run the native GPU workload on reversible page transforms."""
from statistics import median
from time import perf_counter

from codec_timing import Encoder
from gpu_workload import GIB, batches, measure


def standardize(result, pages, indices, runtime, config):
    from autoselect import transform

    def parameters(i):
        return config, pages.descriptor(i)["data_bytes"], pages.shape[-1], pages.element_bytes

    class Transformed:
        forward = 0.0

        def __len__(self):
            return len(indices)

        def __getitem__(self, pos):
            i = indices[pos]
            raw, args = pages[i], parameters(i)
            start = perf_counter()
            data = transform(raw, *args)
            self.forward += perf_counter() - start
            if len(data) != len(raw):
                raise ValueError("Transform changed page size")
            return data

    source = Transformed()
    encoder = Encoder(runtime, pages[indices[0]])
    merged = runtime.route.mode == "GPU-GPU"
    runs = []
    inverse = 0.0
    pos = 0
    partial = bytearray()
    for parts in batches(source):
        frames = [b"".join(parts)] if merged else parts
        # measure checks every decoded byte against frames before inversion.
        runs.append(measure(runtime, encoder, frames))
        del frames
        for part in parts:
            i = indices[pos]
            raw = pages[i]
            partial.extend(part)
            if len(partial) < len(raw):
                continue
            args = parameters(i)
            data = bytes(partial)
            start = perf_counter()
            restored = transform(data, *args, inverse=True)
            inverse += perf_counter() - start
            if restored != raw:
                raise ValueError(f"Inverse transform mismatch on page {i}")
            partial.clear()
            pos = (pos + 1) % len(indices)
    # The final padding fragment cannot be inverted independently.
    if partial:
        i = indices[pos]
        raw, args = pages[i], parameters(i)
        data = transform(raw, *args)
        if not data.startswith(partial):
            raise ValueError("Invalid padding fragment")
        start = perf_counter()
        restored = transform(data, *args, inverse=True)
        inverse += perf_counter() - start
        if restored != raw:
            raise ValueError("Invalid inverse on padding page")
    total = len(runs) * GIB
    result.update(native_enc=result["enc"], native_dec=result["dec"],
                  enc=total / 2**20 / (source.forward + sum(r["encode_s"] for r in runs)),
                  dec=total / 2**20 / (inverse + sum(median(r["decode_s"]) for r in runs)),
                  workload_bytes=total, workload_batch_bytes=GIB, workload_batches=len(runs),
                  workload_frames=sum(r["frames"] for r in runs), workload_streams=1,
                  workload_framing="merged" if merged else "page", workload_verified=True,
                  workload_reuse=total / result["repeats"][0]["original"],
                  forward_seconds=source.forward, inverse_seconds=inverse, workload_runs=runs)
    return result
