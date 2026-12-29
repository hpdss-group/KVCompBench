"""Official KVCompBench adapter for grouped-scale FP8 offline KV exports.

Recognises mla-kv-merged.v2, mla-kv-hybrid.v1 and dense-kv-merged.v3 files
written by the offline FP8 exporter.  Grouped scales (one FP32 scale per 128
values along the last axis) are represented as a synthetic vector axis so the
existing semantic KV page engine can preprocess the exact FP8 payload bytes.
This is lossless: reshape never copies or changes codewords or scale values.
"""
import torch

_SCHEMAS = ('mla-kv-merged.v2', 'mla-kv-hybrid.v1', 'dense-kv-merged.v3')
_FP8 = {torch.float8_e4m3fn: 'fp8_e4m3fn', torch.float8_e5m2: 'fp8_e5m2'}
GROUP_SIZE = 128


def _metadata(dtype, schema, group_shape, source_shape, formula):
    return {
        'dtype': _FP8[dtype],
        'quantization': {
            'fp8_format': _FP8[dtype].removeprefix('fp8_'),
            'axis': -1,
            'scale': None,
            'scheme': 'grouped-symmetric-absmax',
            'group_size': GROUP_SIZE,
            'group_shape': list(group_shape),
            'source_schema': schema,
            'source_shape': list(source_shape),
            'dequant_formula': formula,
            'requantized': False,
            'storage_dtype': _FP8[dtype],
        },
    }


def adapt_grouped_fp8(value, config):
    """Return (adapted_value, resolved_config) or None if not handled.

    The returned dict has a dense FP8 'data' tensor and an FP32 'scale' tensor
    shaped [..., 1], which is the standard semantic KV contract accepted by
    kv_pages.Pages.  Original tensors are never modified.
    """
    if not isinstance(value, dict) or value.get('schema') not in _SCHEMAS:
        return None
    if not isinstance(value.get('origin'), str) or value['origin'] != 'offline':
        return None
    schema = value['schema']
    resolved = dict(config)

    if schema in ('mla-kv-merged.v2', 'mla-kv-hybrid.v1'):
        # Optional auxiliary BF16 RoPE view of the hybrid export.
        if resolved.get('tensor_key') == 'mla_rope' and schema == 'mla-kv-hybrid.v1':
            rope = value.get('mla_rope')
            if not isinstance(rope, torch.Tensor) or rope.dtype != torch.bfloat16 or rope.ndim != 3:
                return None
            resolved.update(layout='kv', dtype='bf16', tensor_key='data',
                            axes=resolved.get('axes') or 'layer,token,dim')
            return {'data': rope}, resolved
        latent = value.get('mla_latent')
        scales = value.get('mla_scales')
        if not (isinstance(latent, torch.Tensor) and isinstance(scales, torch.Tensor)):
            return None
        if latent.dtype not in _FP8 or scales.dtype != torch.float32 or latent.ndim < 2:
            return None
        dim = int(latent.shape[-1])
        if dim % GROUP_SIZE or scales.shape != latent.shape[:-1] + (dim // GROUP_SIZE,):
            return None
        groups = dim // GROUP_SIZE
        data = latent.reshape(*latent.shape[:-1], groups, GROUP_SIZE)
        scale = scales.unsqueeze(-1)
        meta = _metadata(latent.dtype, schema, (groups, GROUP_SIZE), latent.shape,
                         'x = fp8_latent.float() * mla_scales per group of 128 dims')
        meta['scale'] = scale
        resolved.update(layout='kv', tensor_key='data',
                        axes=resolved.get('axes') or 'layer,token,head,dim',
                        kv_semantics=resolved.get('kv_semantics') or 'shared')
        return meta | {'data': data}, resolved

    # dense-kv-merged.v3: kv [L,KV,T,H,D], kv_scales [L,KV,T,H,G], D = G*128
    kv = value.get('kv')
    scales = value.get('kv_scales')
    if not (isinstance(kv, torch.Tensor) and isinstance(scales, torch.Tensor)):
        return None
    if kv.dtype not in _FP8 or scales.dtype != torch.float32 or kv.ndim != 5:
        return None
    layers, kv_axis, tokens, heads, dim = map(int, kv.shape)
    if dim % GROUP_SIZE:
        return None
    groups = dim // GROUP_SIZE
    if tuple(scales.shape) != (layers, kv_axis, tokens, heads, groups):
        return None
    # Merge the scale group into a synthetic head axis.  Both reshapes keep
    # the original contiguous element order (head, group, 128-dims).
    data = kv.reshape(layers, kv_axis, tokens, heads, groups, GROUP_SIZE).reshape(layers, kv_axis, tokens, heads * groups, GROUP_SIZE)
    scale = scales.reshape(layers, kv_axis, tokens, heads * groups).unsqueeze(-1)
    meta = _metadata(kv.dtype, schema, (heads * groups, GROUP_SIZE), kv.shape,
                     'x = kv.float() * kv_scales.repeat_interleave(128, dim=-1)')
    meta['scale'] = scale
    resolved.update(layout='kv', tensor_key='data',
                    axes=resolved.get('axes') or 'layer,kv,token,head,dim',
                    kv_semantics=resolved.get('kv_semantics') or 'separate')
    return meta | {'data': data}, resolved
