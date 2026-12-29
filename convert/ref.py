# 逐层流式的 numpy float32 参考实现：给出标准答案、激活统计；可替换为量化权重比较
import json,numpy as np,time,struct,mmap
from tokenizers import Tokenizer
HF='../hf/'; IDX=json.load(open(HF+'model.safetensors.index.json'))['weight_map']; _m={}
def raw(name):
    f=IDX[name]
    if f not in _m:
        fh=open(HF+f,'rb'); mm=mmap.mmap(fh.fileno(),0,access=mmap.ACCESS_READ); n=struct.unpack('<Q',mm[:8])[0]; _m[f]=(mm,json.loads(mm[8:8+n]),8+n)
    mm,h,o=_m[f]; e=h[name]; a,b=e['data_offsets']
    assert e['dtype'] in('BF16','F16'),e['dtype']
    v=np.frombuffer(mm,np.uint16,(b-a)//2,o+a).reshape(e['shape'])
    return (v.astype(np.uint32)<<16).view(np.float32) if e['dtype']=='BF16' else v.view(np.float16).astype(np.float32)
W={'q':'self_attn.q_proj','k':'self_attn.k_proj','v':'self_attn.v_proj','o':'self_attn.o_proj','g':'mlp.gate_proj','u':'mlp.up_proj','d':'mlp.down_proj'}
N={'n1':'input_layernorm','n2':'post_attention_layernorm','qn':'self_attn.query_layernorm','kn':'self_attn.key_layernorm'}
def layer(l): return {k:raw(f'model.layers.{l}.{n}.weight') for k,n in {**W,**N}.items()}
BASE=10000.0*1000.0**(128/126)
import mlx.core as mx
rms=lambda x,w: x/np.sqrt((x*x).mean(-1,keepdims=True)+1e-5)*w
mr=lambda x,w: x/mx.sqrt((x*x).mean(-1,keepdims=True)+1e-5)*w
def rope(pos):
    a=pos[:,None]/BASE**(np.arange(0,128,2)/128); return mx.array(np.cos(a).astype('f4')),mx.array(np.sin(a).astype('f4'))
def rot(x,c,s): a,b=x[...,:64],x[...,64:]; return mx.concatenate([a*c-b*s,b*c+a*s],-1)
def step(x,p,cs,stat=None):
    x=mx.array(x); T=len(x); c,s=cs; h=mr(x,p['n1'])
    q=(h@p['q'].T).reshape(T,32,128).transpose(1,0,2); k=(h@p['k'].T).reshape(T,8,128).transpose(1,0,2); v=(h@p['v'].T).reshape(T,8,128).transpose(1,0,2)
    q=rot(mr(q,p['qn']),c,s); k=rot(mr(k,p['kn']),c,s); k=mx.repeat(k,4,0); v=mx.repeat(v,4,0)
    a=mx.softmax(q@k.transpose(0,2,1)/128**.5+mx.triu(mx.full((T,T),-1e9),1),-1)
    o=(a@v).transpose(1,0,2).reshape(T,4096); y=x+o@p['o'].T; h2=mr(y,p['n2'])
    g=h2@p['g'].T; f=g*mx.sigmoid(g)*(h2@p['u'].T); r=y+f@p['d'].T
    if stat is not None:
        for n,z in (('attn_in',h),('o_in',o),('ffn_in',h2),('d_in',f)): stat[n]=stat.get(n,0)+np.array((z*z).sum(0))
        stat['xmax']=max(stat.get('xmax',0),mx.abs(r).max().item()); stat['fmax']=max(stat.get('fmax',0),mx.abs(f).max().item())
    return np.array(r)
dev=lambda p:{k:mx.array(v) for k,v in p.items()}
TK=Tokenizer.from_file(HF+'tokenizer.json').compile()
def ids(p): return TK.encode('<|startoftext|>'+p['prompt']+'<|extra_0|>',add_special_tokens=False).ids, TK.encode(p['out']+'<|eos|>',add_special_tokens=False).ids
