"""Held-out search setup, frozen LC measurement, and self-describing decoding."""
from pathlib import Path
import hashlib,json,os,statistics,time
from adapters.benchmark_cpu import CPUBackend
from benchmark_routes import module_at

class Backend(CPUBackend):
    def __init__(self,route):
        super().__init__(route)
        self.api=module_at(route.folder/'api.py');self.config=self.api.config
        self.search=module_at(route.folder/'search.py')
        self.settings=self.config.validate(route.options)
        self.pipeline=None;self.report=None;self.report_path=None;self.gpu_engine=None
        self.stream=None
        if 'GPU' in route.mode:
            import torch
            self.torch=torch;self.stream=torch.cuda.Stream();self.gpu_engine=self.api.GPU(self.stream)

    def prepare_dataset(self,pages,context):
        indices,measurement=self.search.split_pages(pages,self.settings['calibration_pages'])
        quota=max(1,self.settings['sample_bytes']//len(indices))
        sample=b''.join(pages[i][:quota] for i in indices)[:self.settings['sample_bytes']]
        calibration_hash=hashlib.sha256(sample).hexdigest()
        from measurement_identity import portable_installation
        source={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in self.route.folder.glob('*.py')}
        key=dict(version='lc-heldout-pareto-knee-v1',input_sha256=context['input_sha256'],
            mode=self.route.mode,calibration_indices=indices,sample_sha256=calibration_hash,
            calibration_descriptors=[pages.descriptor(i) for i in indices],
            settings=self.settings,source=source,installation=portable_installation(context['installation']),
            environment=context['environment'],cpu_affinity=sorted(os.sched_getaffinity(0)),
            layout=context['layout'],dtype=self.route.dtype)
        digest=hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()
        directory=Path(context['output'])/'lc-search';directory.mkdir(parents=True,exist_ok=True)
        self.report_path=directory/(digest+'.json')
        if self.report_path.exists():
            report=json.loads(self.report_path.read_text())
            if report.get('contract')!=key:raise ValueError('LC cached search contract mismatch')
            selected,front=self.search.knee(report['candidates'])
            if selected['pipeline']!=report['selected_pipeline']:raise ValueError('LC cached search selection mismatch')
        else:
            started=time.perf_counter()
            plans,total=self.search.candidates(self.settings,self.config.COMPONENTS,self.config.TRANSFORMS,self.config.TERMINALS)
            measured=[self.measure_candidate(sample,ids) for ids in plans]
            selected,front=self.search.knee(measured)
            report=dict(contract=key,algorithm='bounded-enumeration-v1',objective='pareto-knee',
                axes=['compression_ratio','harmonic_encode_decode_GB_s'],normalization='linear min-max over Pareto front',
                knee_rule='maximum signed distance above the endpoint chord; utopia distance breaks ties',
                grammar_candidates=total,evaluated_candidates=len(measured),candidates=measured,
                pareto=[r['pipeline'] for r in front],selected_pipeline=selected['pipeline'],
                calibration_pages=indices,measurement_pages=len(measurement),sample_bytes=len(sample),
                search_seconds=time.perf_counter()-started)
            temporary=self.report_path.with_suffix('.tmp');temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(self.report_path)
        self.report=report;self.pipeline=tuple(report['selected_pipeline'])
        self.route.options.update(selected_pipeline=list(self.pipeline),calibration_sha256=calibration_hash,
            calibration_indices=indices,search_contract_sha256=digest,search_protocol='lc-heldout-pareto-knee-v1')
        print('LC_SEARCH_SELECTED',self.route.name,[self.config.COMPONENTS[i] for i in self.pipeline],
              'calibration_pages',len(indices),'measurement_pages',len(measurement),'report',str(self.report_path),flush=True)
        return measurement

    def measure_candidate(self,raw,pipeline):
        from codec_timing import gpu_call
        repeats=self.settings['repeats'];enc=[];dec=[]
        gpu_encode=self.route.mode.startswith('GPU-')
        gpu_decode=self.route.mode.endswith('-GPU')
        if gpu_encode:
            prepared=self.gpu_engine.prepare_encode(raw,pipeline);self.stream.synchronize()
            self.gpu_engine.encode(prepared);self.stream.synchronize()
            for _ in range(repeats):
                value,seconds=gpu_call(lambda:self.gpu_engine.encode(prepared),self.stream);enc.append(seconds)
            frame=self.gpu_engine.finish_encode(value,len(raw))
        else:
            self.api.compress_pipeline(raw,pipeline)
            for _ in range(repeats):
                start=time.perf_counter();frame=self.api.compress_pipeline(raw,pipeline);enc.append(time.perf_counter()-start)
        if self.api.decompress(frame,len(raw),{})!=raw:raise ValueError('LC candidate CPU lossless check failed')
        if gpu_decode:
            prepared=self.gpu_engine.prepare_decode([frame],[len(raw)]);self.stream.synchronize()
            prepared['call']();self.stream.synchronize()
            for _ in range(repeats):
                value,seconds=gpu_call(prepared['call'],self.stream);dec.append(seconds)
            restored=value[0].cpu().numpy().tobytes()
        else:
            for _ in range(repeats):
                start=time.perf_counter();restored=self.api.decompress(frame,len(raw),{});dec.append(time.perf_counter()-start)
        if restored!=raw:raise ValueError('LC candidate lossless check failed')
        e=statistics.median(enc);d=statistics.median(dec)
        return dict(pipeline=list(pipeline),components=[self.config.COMPONENTS[i] for i in pipeline],
                    raw_bytes=len(raw),compressed_bytes=len(frame),cr=len(raw)/len(frame),
                    encode_gb_s=len(raw)/e/1e9,decode_gb_s=len(raw)/d/1e9,
                    throughput_gb_s=2*len(raw)/(e+d)/1e9,encode_seconds=e,decode_seconds=d)

    def setup(self,sample):
        if self.pipeline is None:
            # Doctor has no dataset partition. Its small payload tests only the
            # frozen memory interface; real search runs through prepare_dataset.
            self.pipeline=self.api.pipeline_ids(('BIT_2','RLE_1'))

    def prepare_encode(self,raw):
        return self.gpu_engine.prepare_encode(raw,self.pipeline) if self.route.mode.startswith('GPU-') else raw
    def encode(self,prepared):
        return self.gpu_engine.encode(prepared) if self.route.mode.startswith('GPU-') else self.api.compress_pipeline(prepared,self.pipeline)
    def finish_encode(self,value,size):
        return self.gpu_engine.finish_encode(value,size) if self.route.mode.startswith('GPU-') else bytes(value)
    def prepare_decode(self,frames,sizes):return self.gpu_engine.prepare_decode(frames,sizes)
    def decode_signature(self,sizes):return tuple(sizes)
    def validate_decoded(self,parts,prepared):return self.gpu_engine.validate(parts,prepared)
    def cpu_decoder(self):return lambda frame,size:self.api.decompress(frame,size,{})
    def result_metadata(self):
        if self.report is None:return {}
        return dict(lc_pipeline=' '.join(self.config.COMPONENTS[i] for i in self.pipeline) or 'RAW',
                    lc_search_objective='pareto-knee',lc_search_seconds=self.report['search_seconds'],
                    lc_search_candidates=self.report['evaluated_candidates'],
                    lc_calibration_pages=len(self.report['calibration_pages']),
                    lc_measurement_pages=self.report['measurement_pages'],lc_search_report=str(self.report_path))
