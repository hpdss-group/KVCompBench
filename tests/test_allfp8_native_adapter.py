import torch
from allfp8_native_adapter import AllFP8NativePages, ROW_BYTES, SCHEMA

def test_native_rows_packed_losslessly():
    n=3
    fp8=torch.arange(n*512,dtype=torch.int32).to(torch.uint8).reshape(n,512).view(torch.float8_e4m3fn)
    ns=torch.arange(n*7,dtype=torch.int32).to(torch.uint8).reshape(n,7)
    rs=torch.arange(n,dtype=torch.float32)+1
    val={'schema':SCHEMA,'stages':{'prefill':{'tensors':{'kv_0':{'fp8_kv':fp8,'nope_scales_ue8m0':ns,'rope_scales':rs}},'records':{'kv_0':{'descriptor':['dsv4_swa_kv',0]}}}}}
    import tempfile,os
    fd,path=tempfile.mkstemp(suffix='.pt'); os.close(fd); torch.save(val,path)
    try:
        p=AllFP8NativePages(path,{})
        assert ROW_BYTES==523 and len(p)==n and not p.raw_only
        raw=p[0]; assert len(raw)==523 and raw[:512]==bytes(fp8[0].view(torch.uint8).tolist()) and raw[512:519]==bytes(ns[0].tolist())
    finally: os.unlink(path)
