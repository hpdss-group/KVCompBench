"""Tensor-aware BF16 and scaled FP8 pages with byte-exact payload layouts."""
import configparser
import itertools
import bisect
import math
from pathlib import Path
from importlib import import_module


def sibling(name):
    return import_module('.' + name, __package__) if __package__ else import_module(name)


class Pages:
    def __new__(cls, path, config):
        if config.get("native_kv", "false").lower() == "true":
            from allfp8_native_adapter import AllFP8NativePages, is_allfp8_native
            if is_allfp8_native(path):
                return AllFP8NativePages(path, config)
            return sibling('native_kv_pages').NativePages(path, config)
        if config.get("layout") == "raw_bundle":
            return sibling('raw_bundle_pages').RawBundlePages(path, config)
        load_input, resolve_tensor = sibling('input_formats').load_input, sibling('input_formats').resolve_tensor
        TensorTreePages = sibling('tensor_tree_pages').TensorTreePages
        import torch
        value = load_input(path, config)
        # Official adapter for grouped-scale FP8 offline KV exports.
        from grouped_fp8_adapter import adapt_grouped_fp8
        adapted = adapt_grouped_fp8(value, config)
        if adapted is not None:
            value, config = adapted
        if isinstance(value, dict) and value.get('schema') == 'kvcompbench.raw-bundle.v1':
            RawBundlePages = sibling('raw_bundle_pages').RawBundlePages
            resolved = dict(config)
            if config.get('layout', 'auto') == 'auto' and 'block_bytes' in value:
                resolved['block_bytes'] = value['block_bytes']
            obj = RawBundlePages(path, resolved)
            obj.config = dict(resolved, layout='raw_bundle')
            return obj
        if config.get('layout') == 'tensor_tree':
            return TensorTreePages(path, config, value)
        tensor, resolved = resolve_tensor(value, config)
        supported = (torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2)
        if tensor is None or tensor.dtype not in supported or tensor.layout != torch.strided or tensor.is_quantized:
            if config.get('layout') == 'kv':
                raise ValueError('Semantic KV pages require a single BF16/FP8 tensor; use layout = tensor_tree for raw tensor collections')
            return TensorTreePages(path, config, value)
        if tensor.layout != torch.strided or tensor.is_quantized:
            raise ValueError('Semantic KV input must be a dense, non-quantized tensor')
        if tensor.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and config.get('layout', 'auto') == 'auto':
            metadata = value if isinstance(value, dict) else {}
            quantization = metadata.get('quantization', {})
            scale = metadata.get('scale', quantization.get('scale') if isinstance(quantization, dict) else None)
            standard_scale = isinstance(scale, torch.Tensor) and scale.dtype == torch.float32 and list(scale.shape) == list(tensor.shape[:-1])+[1]
            if not standard_scale and config.get('fp8_unscaled', 'false').lower() != 'true':
                return TensorTreePages(path, dict(config, layout='tensor_tree'), value)
        obj = super().__new__(cls)
        obj._input = value, tensor, resolved
        return obj

    def __init__(self, path, config):
        import torch
        self.torch = torch
        value, self.tensor, config = self._input
        del self._input
        self.metadata = value if isinstance(value, dict) else {}
        names = {torch.bfloat16: 'bf16', torch.float8_e4m3fn: 'fp8_e4m3fn', torch.float8_e5m2: 'fp8_e5m2'}
        if not isinstance(self.tensor, torch.Tensor) or self.tensor.dtype not in names:
            raise ValueError('Expected BF16, FP8 E4M3FN or FP8 E5M2 tensor')
        self.dtype = names[self.tensor.dtype]
        if config.get('dtype', 'auto') not in ('auto', self.dtype):
            raise ValueError('Configured dtype does not match stored tensor')
        self.element_bytes = self.tensor.element_size()
        self.shape = list(self.tensor.shape)
        self.scale = None
        quantization = self.metadata.get('quantization', {})
        if self.dtype.startswith('fp8'):
            self.scale = self.metadata.get('scale')
            if self.scale is None:
                self.scale = quantization.get('scale')
            if self.scale is None and config.get('fp8_unscaled', 'false').lower() == 'true':
                pass
            elif not isinstance(self.scale, torch.Tensor):
                raise ValueError('FP8 input has no scale: provide an FP32 scale, or explicitly set fp8_unscaled = true')
            elif self.scale.dtype != torch.float32 or list(self.scale.shape) != self.shape[:-1] + [1]:
                raise ValueError('FP8 scale must be FP32 with one value per last-axis vector')
            axis = quantization.get('axis', self.metadata.get('scale_axis', -1))
            if axis not in (-1, len(self.shape)-1, [len(self.shape)-1], [-1]):
                raise ValueError('Unsupported FP8 quantization axis')
            if quantization.get('fp8_format', self.dtype.removeprefix('fp8_')) != self.dtype.removeprefix('fp8_'):
                raise ValueError('Quantization format does not match stored FP8 dtype')
        self.page_format = 'data+fp32-scale-v1' if self.scale is not None else 'tensor-bytes-v1'
        keys = ('format', 'conversion', 'key_value_shared', 'prequant_bf16_exactly_recoverable', 'source_fp8_dtype',
                'source_file', 'source_format', 'source_dtype', 'pre_quantization_dtype', 'stored_dtype', 'scheme',
                'shape_semantics', 'quantization_metrics')
        self.dataset_metadata = {k: self.metadata[k] for k in keys if k in self.metadata}
        metadata_snapshot = sibling('input_metadata').metadata_snapshot
        self.dataset_metadata.update(metadata_snapshot(self.metadata))
        source_dtype = self.metadata.get('pre_quantization_dtype', self.metadata.get('source_dtype'))
        self.quantization_origin = 'requantized_bf16' if self.scale is not None and source_dtype == 'torch.bfloat16' else 'unspecified'
        self.dataset_metadata.update(storage_dtype=self.dtype, page_format=self.page_format, quantization_origin=self.quantization_origin)
        self.dataset_metadata.update(input_adapter='tensor-v2', selected_payload=config['tensor_key'])
        if self.scale is not None:
            self.dataset_metadata['quantization'] = {k: v for k, v in quantization.items() if k != 'scale'}
            self.dataset_metadata.update(scale_shape=list(self.scale.shape), scale_dtype='fp32',
                                         scale_axis=self.metadata.get('scale_axis', len(self.shape)-1))
        self.config = dict(config)
        self.layout = config['layout']
        if self.tensor.numel() == 0:
            raise ValueError('Input tensor is empty')
        if self.layout == 'flat':
            self.block_bytes = int(config['block_bytes'])
            if self.block_bytes <= 0 or self.block_bytes % self.element_bytes:
                raise ValueError('Flat block size must align to the tensor element size')
            self.flat_data_bytes = self.tensor.numel()*self.element_bytes
            total = self.flat_data_bytes + (self.scale.numel()*4 if self.scale is not None else 0)
            self.flat_bytes = total
            self.count = math.ceil(total/self.block_bytes)
        else:
            self.axes = [x.strip() for x in config['axes'].split(',')]
            if len(self.axes) != len(self.shape) or len(set(self.axes)) != len(self.axes) or not {'layer', 'token'} <= set(self.axes):
                raise ValueError('Explicit unique layer/token axes required')
            if any(x not in {'layer', 'kv', 'batch', 'head', 'token', 'dim', 'latent'} for x in self.axes):
                raise ValueError('Unsupported axis name')
            if config.get('kv_semantics') == 'shared' and 'kv' in self.axes:
                raise ValueError('Shared latent cannot have a fabricated K/V axis')
            if self.scale is not None and self.axes[-1] not in ('dim', 'latent'):
                raise ValueError('Scaled FP8 requires dim or latent as the last axis')
            self.token_axis = self.axes.index('token')
            self.tokens = int(config['page_tokens'])
            if self.tokens <= 0:
                raise ValueError('page_tokens must be positive')
            self.outer_axes = [i for i, x in enumerate(self.axes) if x in ('layer', 'batch')]
            self.outer = list(itertools.product(*(range(self.shape[i]) for i in self.outer_axes)))
            self.request_offsets = self.metadata.get('request_row_offsets')
            self.request_ends = None
            if self.request_offsets is not None:
                offsets = self.request_offsets
                if ('batch' in self.axes or not isinstance(offsets, (list, tuple))
                        or len(offsets) < 2 or any(type(x) is not int for x in offsets)
                        or offsets[0] != 0 or offsets[-1] != self.shape[self.token_axis]
                        or any(a > b for a, b in zip(offsets, offsets[1:]))):
                    raise ValueError('Invalid explicit request boundaries')
                self.request_ends = []
                total = 0
                for start, stop in zip(offsets, offsets[1:]):
                    total += math.ceil((stop-start)/self.tokens)
                    self.request_ends.append(total)
                self.per_outer = total
                self.dataset_metadata['request_row_offsets'] = list(offsets)
            else:
                self.per_outer = math.ceil(self.shape[self.token_axis]/self.tokens)
            self.count = len(self.outer)*self.per_outer
            elements = self.tokens*math.prod(n for i, n in enumerate(self.shape) if i not in self.outer_axes+[self.token_axis])
            self.block_bytes = elements*self.element_bytes
            if self.scale is not None:
                self.block_bytes += elements//self.shape[-1]*4

    def __len__(self):
        return self.count

    def descriptor(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self.layout == 'flat':
            start = index*self.block_bytes
            size = min(self.block_bytes, self.flat_bytes-start)
            data_bytes = max(0, min(size, self.flat_data_bytes-start))
            result = dict(index=index, byte_start=start, layout='flat')
        else:
            outer, page = divmod(index, self.per_outer)
            request = None
            if self.request_ends is not None:
                request = bisect.bisect_right(self.request_ends, page)
                preceding = self.request_ends[request-1] if request else 0
                start = self.request_offsets[request] + (page-preceding)*self.tokens
                stop = min(start+self.tokens, self.request_offsets[request+1])
            else:
                start = page*self.tokens
                stop = min(start+self.tokens, self.shape[self.token_axis])
            elements = (stop-start)*math.prod(n for i, n in enumerate(self.shape) if i not in self.outer_axes+[self.token_axis])
            data_bytes = elements*self.element_bytes
            size = data_bytes+(elements//self.shape[-1]*4 if self.scale is not None else 0)
            result = dict(index=index, layout='kv', coordinates={self.axes[i]: v for i, v in zip(self.outer_axes, self.outer[outer])},
                          token_start=start, token_stop=stop, axes=self.axes, kv_semantics=self.config.get('kv_semantics', 'separate'))
            if request is not None:
                result['coordinates']['request'] = request
        result.update(storage_dtype=self.dtype, page_format=self.page_format, data_bytes=data_bytes,
                      scale_offset=data_bytes, scale_bytes=size-data_bytes, raw_bytes=size)
        return result

    def __getitem__(self, index):
        descriptor = self.descriptor(index)
        if self.layout == 'flat':
            tensor_bytes = sibling('tensor_tree_pages').tensor_bytes
            start = index*self.block_bytes
            stop = min(self.flat_bytes, start+self.block_bytes)
            parts = []
            if start < self.flat_data_bytes:
                parts.append(tensor_bytes(self.tensor, start//self.element_bytes,
                                          min(stop, self.flat_data_bytes)//self.element_bytes))
            if stop > self.flat_data_bytes:
                a, b = max(0, start-self.flat_data_bytes), stop-self.flat_data_bytes
                # A BF16-sized block can bisect an FP32 scale element.
                raw = tensor_bytes(self.scale, a//4, (b+3)//4)
                parts.append(raw[a%4:a%4+b-a])
            return b''.join(parts)
        slices = [slice(None)]*len(self.shape)
        for i, v in zip(self.outer_axes, self.outer[index//self.per_outer]):
            slices[i] = slice(v, v+1)
        slices[self.token_axis] = slice(descriptor['token_start'], descriptor['token_stop'])
        data = self.tensor[tuple(slices)].contiguous().view(self.torch.uint8).numpy().tobytes()
        if self.scale is not None:
            data += self.scale[tuple(slices)].contiguous().view(self.torch.uint8).numpy().tobytes()
        return data

    def split_page(self, index, raw):
        descriptor = self.descriptor(index)
        if len(raw) != descriptor['raw_bytes']:
            raise ValueError('Decoded page size mismatch')
        boundary = descriptor['scale_offset']
        return raw[:boundary], raw[boundary:]


def dataset_configs(settings):
    c = configparser.ConfigParser(interpolation=None);c.optionxform=str
    c.read(settings, encoding='utf-8')
    result = {}
    for filename, block in c['benchmark_datasets'].items():
        relative_input = sibling('input_collection').relative_input
        relative_input(filename)
        section = 'dataset:'+filename
        values = dict(c[section]) if c.has_section(section) else {}
        values.setdefault('layout', 'auto')
        if values.get('layout') not in ('auto', 'kv', 'flat', 'raw_bundle', 'tensor_tree'):
            raise ValueError('layout must be auto, kv, flat, raw_bundle or tensor_tree')
        values['block_bytes'] = int(block)
        result[filename] = values
    return result


class PageSubset:
    def __init__(self, base, indices):
        self.base = base
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getattr__(self, key):
        return getattr(self.base, key)

    def __getitem__(self, index):
        return self.base[self.indices[index]]

    def descriptor(self, index):
        return dict(self.base.descriptor(self.indices[index]), validation_source_index=self.indices[index])


def validation_subset(pages):
    return PageSubset(pages, sorted(set([0, min(1, len(pages)-1), pages.per_outer-1 if pages.layout == 'kv' else len(pages)-1])))
