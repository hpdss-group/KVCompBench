"""GPU benchmark adapter for the unofficial BF16 reproduction."""
from benchmark_routes import module_at
from adapters.benchmark_cpu import CPUBackend
from adapters.nvcomp_benchmark import upload

class Backend(CPUBackend):
    def __init__(self,route):
        super().__init__(route)
        import torch
        self.torch=torch;self.stream=torch.cuda.Stream();self.thread_safe=False
        self.api=module_at(route.folder/'api.py');self.kernels=module_at(route.folder/'kernels.py')
        self.book=self.api.default_book()
    def setup(self,sample):
        if self._packed_size(len(sample))%2:raise ValueError('BF16 requires even byte length')
        torch=self.torch
        lookup=[15]*256
        for i,v in enumerate(self.book[:7]):lookup[v]=i
        for i,v in enumerate(self.book[8:15]):lookup[v]=i+8
        with torch.cuda.stream(self.stream):self.lut=torch.tensor(lookup,dtype=torch.uint8,device='cuda')
    def _packed_size(self,size):
        return self.api.packed_size(size,{'dtype':self.route.dtype})
    def prepare_encode(self,raw):
        if self._packed_size(len(raw))!=len(raw):raw=raw+bytes(1)
        if len(raw)%2:raise ValueError('BF16 requires even byte length')
        torch=self.torch;n=len(raw)//2;t=(n+255)//256
        maximum=self.api.offsets(n,t,96*t,256*t)[-1]
        with torch.cuda.stream(self.stream):
            x=torch.frombuffer(bytearray(raw),dtype=torch.uint8).to('cuda') if raw else torch.empty(0,dtype=torch.uint8,device='cuda')
            counts=torch.empty((t,2),dtype=torch.int32,device='cuda')
            prefix=torch.empty((t+1,2),dtype=torch.int64,device='cuda');prefix[0].zero_()
            words=torch.empty((maximum+3)//4,dtype=torch.int32,device='cuda')
        return dict(raw=raw,x=x,n=n,t=t,counts=counts,prefix=prefix,words=words)
    def encode(self,p):
        torch=self.torch
        with torch.cuda.stream(self.stream):
            p['words'].zero_()  # Required atomic packing initialization is timed.
            if p['t']:
                self.kernels._count[(p['t'],)](p['x'],self.lut,p['counts'],p['n'],num_warps=8)
                torch.cumsum(p['counts'],dim=0,out=p['prefix'][1:])
                self.kernels._compact[(p['t'],)](p['x'],self.lut,p['prefix'],p['words'].view(torch.uint8),p['words'],p['n'],p['t'],num_warps=8)
        return p
    def finish_encode(self,p,size):
        size=self._packed_size(size)
        if size!=len(p['raw']):raise ValueError('Input size mismatch')
        s,r=map(int,p['prefix'][-1].cpu().tolist());total=self.api.offsets(p['n'],p['t'],s,r)[-1]
        if total>=size:return self.api.header(self.api.RAW,size,0,0,0,self.book)+p['raw']
        body=p['words'].view(self.torch.uint8)[:total].cpu().numpy().tobytes()
        return self.api.header(self.api.MAGIC,size,p['t'],s,r,self.book)+body
    def prepare_decode(self,frames,sizes):
        if len(frames)!=len(sizes):raise ValueError('Frame count mismatch')
        torch=self.torch;infos=[self.api.parse_frame(f,self._packed_size(size)) for f,size in zip(frames,sizes)]
        host,data,starts=upload([bytes(info['body']) for info in infos])
        metadata=[];books=[];tile_frames=[];tile_ids=[];segments=[];cursor=0
        for f,(info,base) in enumerate(zip(infos,starts)):
            metadata.append([info['n'],base,base+info.get('primary',0),base+info.get('secondary',0),base+info.get('rare',0),base+info.get('index',0),int(info['raw']),cursor,info.get('secondary_bytes',0),info.get('rare_bytes',0),0])
            books.extend(info['book']);tile_frames.extend([f]*info['tiles']);tile_ids.extend(range(info['tiles']));segments.append((cursor,sizes[f]));cursor+=info['size']
        meta=torch.tensor(metadata,dtype=torch.int64,device='cuda');book=torch.tensor(books,dtype=torch.uint8,device='cuda')
        fi=torch.tensor(tile_frames,dtype=torch.int32,device='cuda');ti=torch.tensor(tile_ids,dtype=torch.int32,device='cuda');out=torch.empty(cursor,dtype=torch.uint8,device='cuda')
        def call():
            if tile_ids:self.kernels._decode[(len(tile_ids),)](data,meta,book,fi,ti,out,num_warps=8)
            return out
        return dict(call=call,finish=lambda value:[value[start:start+size] for start,size in segments],keep=(host,data,meta,book,fi,ti,out))
    def decode_signature(self,sizes):return tuple(sizes)
    def validate_decoded(self,parts,prepared):pass
    def cpu_decoder(self):return lambda frame,size:self.api.decompress(frame,size,{'dtype':self.route.dtype})
