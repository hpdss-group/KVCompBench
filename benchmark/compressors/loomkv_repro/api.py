"""Unofficial LoomKV BF16 coding reproduction; not an official wire format."""
from pathlib import Path
from collections import Counter
import ast,hashlib,json,struct

HEADER=struct.Struct('<8sQQQQ16s32s8x')
MAGIC=b'LOOMRP01'
RAW=b'LOOMRAW1'
TILE=256

def align4(n):return (n+3)//4*4

def book_bytes(values):
    if len(values)!=14 or any(type(v) is not int or not 0<=v<256 for v in values) or len(set(values))!=14:
        raise ValueError('Codebook must have 14 distinct byte values')
    return bytes(values[:7]+[0]+values[7:]+[0])

def default_book():
    tree=ast.parse((Path(__file__).parent/'codebook.py').read_text(encoding='utf8'))
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='HIGH_BYTES' for t in node.targets):
            return book_bytes(ast.literal_eval(node.value))
    raise ValueError('Missing HIGH_BYTES in codebook.py')

def validate_book(book):
    if len(book)!=16 or book[7] or book[15]:raise ValueError('Invalid codebook layout')
    book_bytes(list(book[:7]+book[8:15]))

def header(magic,size,tiles,secondary,rare,book):
    validate_book(book)
    return HEADER.pack(magic,size,tiles,secondary,rare,book,hashlib.sha256(book).digest())

def offsets(n,t,s,r):
    primary=align4(n);secondary=primary+96*t;rare=align4(secondary+s);index=align4(rare+r)
    return primary,secondary,rare,index,index+36*((t+7)//8)

def pack3(values):
    out=bytearray(((len(values)+7)//8)*3)
    for i,value in enumerate(values):
        bit=i*3;out[bit//8]|=(value<<(bit%8))&255
        if bit%8>5:out[bit//8+1]|=value>>(8-bit%8)
    return bytes(out)

def unpack3(data,i):
    bit=i*3;off=bit//8;shift=bit%8
    if off>=len(data):raise ValueError('Truncated symbol stream')
    word=data[off]
    if shift>5:
        if off+1>=len(data):raise ValueError('Truncated symbol stream')
        word|=data[off+1]<<8
    return (word>>shift)&7

def make_frame(raw,book=None):
    if not isinstance(raw,bytes) or len(raw)%2:raise ValueError('BF16 requires an even byte length')
    book=default_book() if book is None else book;validate_book(book)
    n=len(raw)//2;t=(n+255)//256
    lut={v:i for i,v in enumerate(book[:7])};lut.update({v:i+8 for i,v in enumerate(book[8:15])})
    prim=[];secondary=[];rare=[];starts=[];s=r=0
    for tile in range(t):
        starts.append((s,r));primary=[];sec=[];esc=[]
        for high in raw[2*tile*256+1:min(2*(tile+1)*256,len(raw)):2]:
            code=lut.get(high,15);primary.append(code if code<7 else 7)
            if code>=8:
                sec.append(code-8 if code<15 else 7)
                if code==15:esc.append(high)
        primary.extend([0]*(256-len(primary)));prim.append(pack3(primary));b=pack3(sec);secondary.append(b);rare.append(bytes(esc));s+=len(b);r+=len(esc)
    pbase,sbase,rbase,ibase,total=offsets(n,t,s,r)
    if total>=len(raw):return header(RAW,len(raw),0,0,0,book)+raw
    body=bytearray(total);body[:n]=raw[::2];body[pbase:pbase+96*t]=b''.join(prim);body[sbase:sbase+s]=b''.join(secondary);body[rbase:rbase+r]=b''.join(rare)
    for tile,(a,b) in enumerate(starts):
        group=tile//8;inside=tile%8;start=ibase+group*36
        if inside==0:struct.pack_into('<II',body,start,a,b)
        else:
            sa,ra=starts[group*8];struct.pack_into('<I',body,start+8+4*(inside-1),(a-sa)|((b-ra)<<16))
    return header(MAGIC,len(raw),t,s,r,book)+body

def parse_frame(frame,expected=None):
    if len(frame)<HEADER.size:raise ValueError('Truncated LoomKV reproduction frame')
    magic,size,t,s,r,book,digest=HEADER.unpack_from(frame);validate_book(book)
    if digest!=hashlib.sha256(book).digest() or size%2 or expected is not None and size!=expected:
        raise ValueError('Invalid size or codebook digest')
    body=memoryview(frame)[HEADER.size:]
    if magic==RAW:
        if t or s or r or len(body)!=size:raise ValueError('Invalid raw record')
        return dict(raw=True,size=size,n=size//2,tiles=(size//2+255)//256,body=body,book=book)
    if magic!=MAGIC or not size or t!=(size//2+255)//256:raise ValueError('Invalid compressed record')
    n=size//2;pbase,sbase,rbase,ibase,total=offsets(n,t,s,r)
    if s>96*t or r>n or len(body)!=total:raise ValueError('Invalid stream lengths')
    starts=[]
    for tile in range(t):
        group=tile//8;inside=tile%8;base=ibase+group*36
        a,b=struct.unpack_from('<II',body,base)
        if inside:
            rel=struct.unpack_from('<I',body,base+8+4*(inside-1))[0];a+=rel&65535;b+=rel>>16
        if not 0<=a<=s or not 0<=b<=r or a%3:raise ValueError('Invalid tile index')
        starts.append((a,b))
    if starts[0]!=(0,0):raise ValueError('Invalid first tile offset')
    ends=starts[1:]+[(s,r)]
    for tile,((a,b),(end_s,end_r)) in enumerate(zip(starts,ends)):
        if not 0<=end_s-a<=96 or not 0<=end_r-b<=min(256,n-tile*256):raise ValueError('Invalid tile span')
    return dict(raw=False,size=size,n=n,tiles=t,body=body,book=book,primary=pbase,secondary=sbase,rare=rbase,index=ibase,secondary_bytes=s,rare_bytes=r,starts=starts,ends=ends)

def restore(frame,expected=None):
    info=parse_frame(frame,expected);body=info['body']
    if info['raw']:return bytes(body)
    out=bytearray(info['size']);out[::2]=body[:info['n']];book=info['book']
    for tile,((s,r),(end_s,end_r)) in enumerate(zip(info['starts'],info['ends'])):
        primary=body[info['primary']+96*tile:info['primary']+96*(tile+1)];sec=body[info['secondary']+s:info['secondary']+end_s];escape=body[info['rare']+r:info['rare']+end_r];isec=iraw=0
        for i in range(min(256,info['n']-tile*256)):
            code=unpack3(primary,i)
            if code<7:high=book[code]
            else:
                code=unpack3(sec,isec);isec+=1
                if code<7:high=book[8+code]
                else:
                    if iraw>=len(escape):raise ValueError('Truncated raw escape stream')
                    high=escape[iraw];iraw+=1
            out[2*(tile*256+i)+1]=high
        if len(sec)!=3*((isec+7)//8) or iraw!=len(escape):raise ValueError('Invalid escape counts')
    return bytes(out)

def packed_size(size,metadata):
    dtype=(metadata or {}).get('dtype','bf16')
    if dtype=='bf16':return size
    if dtype in ('fp8_e4m3fn','fp8_e5m2'):return size+size%2
    raise ValueError('Unsupported LoomKV dtype')

def compress(raw,metadata):
    size=packed_size(len(raw),metadata)
    if size!=len(raw):raw=raw+bytes(1)
    return make_frame(raw)

def decompress(frame,expected_bytes,metadata=None):return restore(frame,packed_size(expected_bytes,metadata))[:expected_bytes]
