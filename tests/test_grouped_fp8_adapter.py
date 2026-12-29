import torch
from grouped_fp8_adapter import adapt_grouped_fp8

def test_mla_grouped():
    latent=torch.zeros((2,5,512),dtype=torch.float8_e4m3fn)
    scales=torch.ones((2,5,4),dtype=torch.float32)
    val={'schema':'mla-kv-merged.v2','origin':'offline','mla_latent':latent,'mla_scales':scales}
    out,cfg=adapt_grouped_fp8(val,{'layout':'kv'})
    assert out['data'].shape==(2,5,4,128) and out['scale'].shape==(2,5,4,1)
    assert cfg['axes']=='layer,token,head,dim' and cfg['kv_semantics']=='shared'

def test_dense_grouped():
    kv=torch.zeros((2,2,5,4,256),dtype=torch.float8_e5m2)
    scales=torch.ones((2,2,5,4,2),dtype=torch.float32)
    val={'schema':'dense-kv-merged.v3','origin':'offline','kv':kv,'kv_scales':scales}
    out,cfg=adapt_grouped_fp8(val,{'layout':'kv'})
    assert out['data'].shape==(2,2,5,8,128) and out['scale'].shape==(2,2,5,8,1)
    assert cfg['axes']=='layer,kv,token,head,dim' and cfg['kv_semantics']=='separate'

def test_hybrid_rope_view():
    val={'schema':'mla-kv-hybrid.v1','origin':'offline','mla_latent':torch.zeros((1,2,512),dtype=torch.float8_e4m3fn),'mla_scales':torch.ones((1,2,4),dtype=torch.float32),'mla_rope':torch.zeros((1,2,64),dtype=torch.bfloat16)}
    out,cfg=adapt_grouped_fp8(val,{'layout':'kv','tensor_key':'mla_rope'})
    assert out['data'].dtype==torch.bfloat16 and cfg['dtype']=='bf16'

def test_rejects_online():
    assert adapt_grouped_fp8({'schema':'mla-kv-merged.v2','origin':'online'}, {}) is None
