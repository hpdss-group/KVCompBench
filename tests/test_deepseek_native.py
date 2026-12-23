from pathlib import Path
import configparser, json, sys, tempfile
import torch

root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'benchmark/compression_framework'), str(root/'benchmark/autoselection')]
from kv_pages import Pages
from page_alignment import aligned_dataset_configs
from autoselect import transform
from preprocessing_configs import CONFIGS


def snapshot():
    stages={}
    for stage, page_count in (('prefill', 1), ('decode_end', 2)):
        records, tensors = {}, {}
        def add(key, descriptor, pages, width, base):
            data = (torch.arange(pages*width, dtype=torch.int32).remainder(251) + base).remainder(256).to(torch.uint8).reshape(pages, width)
            tensors[key] = data
            records[key] = {'descriptor': descriptor, 'shape': list(data.shape), 'dtype': 'uint8', 'size': data.numel()}
        add('state_0_0', ['dsv4_swa_kv', 0], page_count, 8, 1)
        add('state_0_1', ['dsv4_swa_kv', 1], page_count, 8, 2)
        add('kv_0', ['c1_kv', 20], page_count, 4, 3)
        add('state_1_0', ['c2_request_state', 2], 0, 4, 4)
        stages[stage] = {'records': records, 'tensors': tensors,
                         'metadata': {'page_size': 2, 'page_indices': list(range(page_count))}}
    return {'schema': 'deepseek-native-kv.v1', 'stages': stages}


with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
    tmp=Path(tmp)
    value=snapshot()
    name='sample.pt'
    torch.save(value, tmp/name)
    c=configparser.ConfigParser();c['benchmark']={'lcm_bf16':'0','lcm_fp8':'0'}
    c['benchmark_datasets']={name:'131072'}
    c['dataset:'+name]={'layout':'kv','native_kv':'true','component':'dsv4_swa_kv','stage':'all'}
    settings=tmp/'settings.ini'
    with settings.open('w') as handle: c.write(handle)
    layouts=aligned_dataset_configs(settings, tmp)
    assert list(layouts)==[name]
    layout=layouts[name]
    assert layout['native_format']=='deepseek_stages' and layout['page_tokens']=='2' and layout['dtype']=='raw_bytes'
    pages=Pages(tmp/name, layout)
    assert type(pages).__name__=='DeepSeekNativePages'
    assert len(pages)==6 and pages.block_bytes==8 and pages.tokens==2 and pages.layout=='kv'
    assert pages.dtype=='raw_bytes' and pages.route_dtype=='raw_bytes' and not pages.raw_only
    expected=[]
    for stage, count in (('prefill',2),('decode_end',4)):
        for layer in (0,1):
            t=value['stages'][stage]['tensors'][f'state_0_{layer}']
            expected.extend(t[i].numpy().tobytes() for i in range(count//2))
    actual=[]
    for i in range(len(pages)):
        raw=pages[i]; d=pages.descriptor(i)
        assert len(raw)==d['raw_bytes']==pages.block_bytes
        assert d['component']=='dsv4_swa_kv' and d['stage'] in ('prefill','decode_end')
        assert b''.join(pages.split_page(i, raw))==raw
        actual.append(raw)
    assert actual==expected
    for config in CONFIGS:
        enc=transform(actual[0], config, pages.descriptor(0)['data_bytes'], pages.shape[-1], pages.element_bytes)
        dec=transform(enc, config, pages.descriptor(0)['data_bytes'], pages.shape[-1], pages.element_bytes, inverse=True)
        assert dec==actual[0], config
    prefill=Pages(tmp/name, dict(layout, stage='prefill'))
    assert len(prefill)==2 and prefill.descriptor(0)['stage']=='prefill'
    c1=Pages(tmp/name, dict(layout, component='c1_kv'))
    assert len(c1)==3 and c1.block_bytes==4
    try:
        Pages(tmp/name, dict(layout, component='missing'))
    except ValueError as exc:
        assert 'available' in str(exc)
    else:
        raise AssertionError('missing component must fail')
print('PASS DeepSeek native stage pages, component selection, byte-exact coverage, and preprocessing transforms')