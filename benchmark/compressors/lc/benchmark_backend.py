"""Frozen LC component pipelines; no search or calibration-page partition."""
from adapters.benchmark_cpu import CPUBackend
from benchmark_routes import module_at

class Backend(CPUBackend):
    def __init__(self,route):
        super().__init__(route)
        self.api=module_at(route.folder/'api.py')
        self.pipeline=self.api.pipeline_ids(route.options['pipeline'])
        self.stream=None;self.gpu_engine=None
        if 'GPU' in route.mode:
            import torch
            self.stream=torch.cuda.Stream();self.gpu_engine=self.api.GPU(self.stream)
    def setup(self,sample):pass
    def prepare_encode(self,raw):
        return self.gpu_engine.prepare_encode(raw,self.pipeline) if self.route.mode.startswith('GPU-') else raw
    def encode(self,value):
        return self.gpu_engine.encode(value) if self.route.mode.startswith('GPU-') else self.api.compress_pipeline(value,self.pipeline)
    def finish_encode(self,value,size):
        return self.gpu_engine.finish_encode(value,size) if self.route.mode.startswith('GPU-') else bytes(value)
    def prepare_decode(self,frames,sizes):return self.gpu_engine.prepare_decode(frames,sizes)
    def decode_signature(self,sizes):return tuple(sizes)
    def validate_decoded(self,parts,prepared):return self.gpu_engine.validate(parts,prepared)
    def cpu_decoder(self):return lambda frame,size:self.api.decompress(frame,size,{})
    def result_metadata(self):
        return dict(lc_mode='fixed',lc_pipeline=' '.join(self.api.COMPONENTS[i] for i in self.pipeline),
                    lc_search_seconds=0,lc_search_candidates=0,lc_calibration_pages=0)
