import sys,time,json,numpy as np,coremltools as ct,shutil,os
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
what=sys.argv[1]; n,C=int(sys.argv[2]),int(sys.argv[3]); G=8
D,F,H,KH,hd=4096,14336,32,8,128; f16=types.fp16; h_=np.float16
def lin(x,idx,L,s):
    O,I=idx.shape
    y=mb.conv(x=x,weight=mb.constexpr_lut_to_dense(indices=idx.reshape(O,I,1,1).astype(types.np_uint4_dtype),lut=L.astype(h_).reshape(O//G,1,1,1,16,1)))
    return mb.mul(x=y,y=s.astype(h_).reshape(1,O,1,1))
def norm(x,w,ax,d):   # RMSNorm = 对 [x,-x] 做 LayerNorm
    y=mb.layer_norm(x=mb.concat(values=[x,mb.mul(x=x,y=h_(-1))],axis=ax),axes=[ax],epsilon=h_(1e-5))
    sh=[1]*4; sh[ax]=d; e=[-1]*4; e[ax]=d
    return mb.mul(x=mb.slice_by_size(x=y,begin=[0]*4,size=e),y=w.astype(h_).reshape(sh))
def rot(x,c,s):
    a,b=mb.split(x=x,num_splits=2,axis=-1)
    return mb.concat(values=[mb.sub(x=mb.mul(x=a,y=c),y=mb.mul(x=b,y=s)),mb.add(x=mb.mul(x=b,y=c),y=mb.mul(x=a,y=s))],axis=-1)
T=lambda *s: mb.TensorSpec(s,dtype=f16)
if what=='head':
    import ref; from quant import quant
    E=ref.raw('model.embed_tokens.weight'); nw=ref.raw('model.norm.weight'); E.astype('f2').tofile('embed.f16'); E=np.concatenate([E,np.repeat(E[-1:],128192-len(E),0)])
    @mb.program(input_specs=[T(1,D,1,n)],opset_version=ct.target.iOS18)
    def prog(x):
        x=norm(x,nw,1,D); return tuple(lin(x,*quant(E[i*16024:(i+1)*16024],None,G)) for i in range(8))
    outs=[f'l{i}' for i in range(8)]
else:
    ls=range(int(what)*4,int(what)*4+4)
    def body(x,c,s,m,*kv):
        out=[]; m4=mb.concat(values=[m]*4,axis=2)
        for j,l in enumerate(ls):
            q_=np.load(f'q/{l}.npz'); w=lambda k:(q_[k+'0'],q_[k+'1'],q_[k+'2'])
            h=norm(x,q_['n1'],1,D)
            sp=lambda y,k: mb.transpose(x=mb.reshape(x=y,shape=[1,k,hd,n]),perm=[0,1,3,2])
            q=sp(lin(h,*w('q')),H); k=sp(lin(h,*w('k')),KH); v=sp(lin(h,*w('v')),KH)
            q=rot(norm(q,q_['qn'],3,hd),c,s); k=rot(norm(k,q_['kn'],3,hd),c,s); out+=[k,v]
            K=mb.concat(values=[kv[2*j],k],axis=2); V=mb.concat(values=[kv[2*j+1],v],axis=2)
            q=mb.reshape(x=q,shape=[1,KH,4*n,hd])
            a=mb.softmax(x=mb.add(x=mb.mul(x=mb.matmul(x=q,y=K,transpose_y=True),y=h_(hd**-.5)),y=m4),axis=-1)
            o=mb.reshape(x=mb.matmul(x=a,y=V),shape=[1,H,n,hd])
            o=mb.reshape(x=mb.transpose(x=o,perm=[0,1,3,2]),shape=[1,D,1,n])
            x=mb.add(x=x,y=lin(o,*w('o'))); h=norm(x,q_['n2'],1,D)
            x=mb.add(x=x,y=lin(mb.mul(x=mb.silu(x=lin(h,*w('g'))),y=lin(h,*w('u'))),*w('d')))
        return tuple([x]+out)
    nm=['x','c','s','m']+[f'kv{i}' for i in range(8)]
    ns={'body':body}; exec(f"def f({','.join(nm)}): return body({','.join(nm)})",ns)
    prog=mb.program(input_specs=[T(1,D,1,n),T(1,1,n,64),T(1,1,n,64),T(1,1,n,C+n)]+[T(1,KH,C,hd) for _ in range(8)],opset_version=ct.target.iOS18)(ns['f'])
    outs=['y']+[f'nkv{i}' for i in range(8)]
t=time.time(); fn=prog.functions['main']
m=ct.convert(prog,compute_units=ct.ComputeUnit.CPU_AND_NE,minimum_deployment_target=ct.target.iOS18,compute_precision=ct.precision.FLOAT16,skip_model_load=True)
sp=m.get_spec(); 
for o,new in zip([x.name for x in sp.description.output],outs): ct.utils.rename_feature(sp,o,new,rename_inputs=False)
m=ct.models.MLModel(sp,weights_dir=m.weights_dir,skip_model_load=True)
d=f'm/{what}_{n}_{C}'; os.makedirs('m',exist_ok=True); m.save(d+'.mlpackage'); shutil.rmtree(d+'.mlmodelc',ignore_errors=True)
shutil.move(ct.models.utils.compile_model(d+'.mlpackage'),d+'.mlmodelc'); shutil.rmtree(d+'.mlpackage'); print(what,'%.0fs'%(time.time()-t))
