"""Adapter for deepseek-native-allfp8-kv.v1 (M01/M02 offline all-FP8 rows).

Each native extraction record stores fp8_kv [N,512] (native E4M3 NoPE 448 +
offline E4M3 RoPE 64), nope_scales_ue8m0 [N,7] and rope_scales [N] FP32.
Rows are exposed losslessly as opaque 523-byte pages: 512 FP8 + 7 UE8M0 +
16 FP32 scale bytes. No value is dequantized or re-quantized.
"""
import bisect
from pathlib import Path
import torch

SCHEMA = 'deepseek-native-allfp8-kv.v1'
ROW_BYTES = 523


def is_allfp8_native(path):
    try:
        value = torch.load(str(path), map_location='cpu', weights_only=True, mmap=True)
    except Exception:
        return False
    return isinstance(value, dict) and value.get('schema') == SCHEMA and isinstance(value.get('stages'), dict)


class AllFP8NativePages:
    def __init__(self, path, config, value=None):
        value = torch.load(str(path), map_location='cpu', weights_only=True, mmap=True) if value is None else value
        config = dict(config)
        component = (config.get('component') or 'all').strip()
        stage_filter = (config.get('stage') or 'all').strip()
        if stage_filter not in ('all', 'prefill', 'decode_end'):
            raise ValueError('stage must be all, prefill or decode_end: ' + stage_filter)
        entries = []; available = set()
        for stage_name, stage_value in value['stages'].items():
            tensors = stage_value.get('tensors') or {}
            records = stage_value.get('records') or {}
            for key, item in tensors.items():
                rec = records.get(key, {})
                desc = rec.get('descriptor')
                if isinstance(desc, (list, tuple)) and desc:
                    available.add(str(desc[0]))
                if stage_filter not in ('all', stage_name):
                    continue
                if component != 'all' and not (isinstance(desc, (list, tuple)) and str(desc[0]) == component):
                    continue
                if not isinstance(item, dict) or not isinstance(item.get('fp8_kv'), torch.Tensor):
                    continue
                fp8 = item['fp8_kv']; ns = item.get('nope_scales_ue8m0'); rs = item.get('rope_scales')
                if fp8.dtype != torch.float8_e4m3fn or fp8.ndim != 2 or fp8.shape[1] != 512:
                    raise ValueError('expected E4M3 fp8_kv [N,512] for ' + key)
                n = int(fp8.shape[0])
                if not isinstance(ns, torch.Tensor) or ns.dtype != torch.uint8 or tuple(ns.shape) != (n, 7):
                    raise ValueError('expected uint8 nope_scales_ue8m0 [N,7] for ' + key)
                if not isinstance(rs, torch.Tensor) or rs.dtype != torch.float32 or tuple(rs.shape) != (n,):
                    raise ValueError('expected float32 rope_scales [N] for ' + key)
                if n == 0:
                    continue
                rs_bytes = rs.contiguous().view(torch.uint8).reshape(n, 4)
                packed = torch.cat([fp8.contiguous().view(torch.uint8), ns.contiguous(), rs_bytes], dim=1).contiguous()
                entries.append(dict(stage=stage_name, key=key, descriptor=list(desc) if desc else [component], tensor=packed, pages=n))
        if not entries:
            raise ValueError('DeepSeek all-FP8 native component not found: ' + component + '; available: ' + ', '.join(sorted(available)))
        self.config = dict(config, layout='kv', native_kv='true', native_format='deepseek_allfp8_rows',
                           component=component, stage=stage_filter, dtype='raw_bytes', page_tokens='1')
        self.layout = 'kv'; self.tokens = 1; self.component = component; self.stage = stage_filter
        self.raw_only = False; self.dtype = 'raw_bytes'; self.route_dtype = 'raw_bytes'
        self.page_format = 'deepseek-allfp8-row-v1'; self.quantization_origin = 'native_nope_plus_offline_rope_fp8'
        self.metadata = value; self.entries = entries; self.item_len = ROW_BYTES; self.element_bytes = 1
        self.ends = []; total = 0
        for entry in entries:
            total += entry['pages']; self.ends.append(total)
        self.count = total; self.shape = [total, ROW_BYTES]; self.block_bytes = ROW_BYTES; self.record_bytes = ROW_BYTES
        self.per_outer = total; self.tensor = entries[0]['tensor']
        self.dataset_metadata = dict(
            source_file=config.get('source_file') or Path(path).name, component=component, stage=stage_filter,
            schema=SCHEMA, storage_dtype='raw_bytes',
            page_format=self.page_format, quantization_origin=self.quantization_origin, page_tokens=1,
            original_dtypes=['float8_e4m3fn', 'uint8', 'float32'],
            precision='packed row: 448 native E4M3 NoPE + 64 offline E4M3 RoPE + 7 UE8M0 NoPE scale bytes + 1 FP32 RoPE scale (4 bytes)',
            row_layout=dict(fp8_kv=[0,512], nope_scales_ue8m0=[512,519], rope_scales_fp32=[519,523]),
            raw_bytes=total * ROW_BYTES, input_adapter='deepseek-native-allfp8-v1',
            native_records=[dict(stage=e['stage'], key=e['key'], descriptor=e['descriptor'], shape=[e['pages'], ROW_BYTES], pages=e['pages']) for e in entries])
        try:
            from input_metadata import metadata_snapshot
            self.dataset_metadata['input_metadata'] = metadata_snapshot(value)
        except Exception:
            pass

    def __len__(self): return self.count

    def _location(self, index):
        if not 0 <= index < self.count: raise IndexError(index)
        group = bisect.bisect_right(self.ends, index)
        prior = self.ends[group - 1] if group else 0
        return self.entries[group], index - prior

    def descriptor(self, index):
        entry, page_index = self._location(index)
        return dict(index=index, layout='kv', component=self.component, stage=entry['stage'], record_key=entry['key'],
                    record_descriptor=entry['descriptor'], page_index=page_index, page_tokens=self.tokens,
                    storage_dtype=self.dtype, page_format=self.page_format, data_bytes=ROW_BYTES, scale_bytes=0,
                    scale_offset=ROW_BYTES, raw_bytes=ROW_BYTES)

    def __getitem__(self, index):
        entry, page_index = self._location(index)
        return entry['tensor'][page_index].contiguous().numpy().tobytes()

    def split_page(self, index, raw):
        if len(raw) != ROW_BYTES: raise ValueError('DeepSeek all-FP8 page byte count mismatch')
        return raw, b''
