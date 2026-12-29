# 全模型逐层前向：标准答案 + 激活统计，同一趟里并行评估量化版
import sys,json,time,numpy as np,ref; from quant import quant,deq
P=json.load(open('../pairs.json')); S=[a+b for a,b in map(ref.ids,P)]; NP=[len(ref.ids(p)[0]) for p in P]
cal=[i for i in range(len(S)) if i%2==0]; ev=[i for i in range(len(S)) if i%2==1]
mode=sys.argv[1]
E=ref.raw('model.embed_tokens.weight'); t0=time.time()
def logits(X,use):   # 只取译文位置
    n=ref.raw('model.norm.weight'); H=np.concatenate([ref.rms(X[i],n)[NP[i]-1:-1] for i in use]); T=np.concatenate([S[i][NP[i]:] for i in use]); return np.array(ref.mx.array(H)@ref.mx.array(E).T),T
def lsm(z): z=z-z.max(-1,keepdims=True); return z-np.log(np.exp(z).sum(-1,keepdims=True))
if mode=='ref':
    X=[E[s] for s in S]; st=[]
    for l in range(32):
        p=ref.dev(ref.layer(l)); d={}
        for i in range(len(S)): X[i]=ref.step(X[i],p,ref.rope(np.arange(len(S[i]))),d if i%2==0 else None)
        st.append(d); print(l,'%.0fs xmax %.0f fmax %.0f'%(time.time()-t0,d['xmax'],d['fmax']),flush=True)
    np.savez('stats.npz',**{f'{l}.{k}':v for l,d in enumerate(st) for k,v in d.items()})
    z,T=logits(X,ev[:8]); L=lsm(z); np.savez('ref.npz',L=L.astype('f2'),T=T); print('标准模型 译文 NLL %.4f top1 %.4f'%(-L[np.arange(len(T)),T].mean(),(L.argmax(-1)==T).mean()))
elif mode=='gguf':
    sys.path.insert(0,'../lc/gguf-py'); import gguf,os
    T_={t.name:t for t in gguf.GGUFReader(os.path.expanduser('~/local-translate/Hy-MT3-7B-fast.gguf')).tensors}
    gd=lambda n: gguf.quants.dequantize(T_[n].data,T_[n].tensor_type).astype('f4')
    M=dict(q='attn_q',k='attn_k',v='attn_v',o='attn_output',g='ffn_gate',u='ffn_up',d='ffn_down',n1='attn_norm',n2='ffn_norm',qn='attn_q_norm',kn='attn_k_norm')
    use=ev[:8]; Eq=gd('token_embd.weight'); X=[Eq[S[i]] if i in use else None for i in range(len(S))]
    for l in range(32):
        p=ref.dev({k:gd(f'blk.{l}.{n}.weight') for k,n in M.items()})
        for i in use: X[i]=ref.step(X[i],p,ref.rope(np.arange(len(S[i]))))
    E=Eq; r=np.load('ref.npz'); z,T=logits(X,use); L=lsm(z); A=r['L'].astype('f4')
    print('线上 GGUF: 译文 NLL %.4f  KL %.4f  与原模型 top1 一致 %.4f'%(-L[np.arange(len(T)),T].mean(),(np.exp(A)*(A-L)).sum(-1).mean(),(L.argmax(-1)==A.argmax(-1)).mean()))
else:
    import os; st=np.load('stats.npz'); use=ev[:8]; X=[E[S[i]] if i in use else None for i in range(len(S))]; G=int(sys.argv[2]); wt=sys.argv[3]=='w'; os.makedirs('q',exist_ok=True)
    HK=dict(q='attn_in',k='attn_in',v='attn_in',o='o_in',g='ffn_in',u='ffn_in',d='d_in')
    from concurrent.futures import ThreadPoolExecutor
    for l in range(32):
        p=ref.layer(l)
        with ThreadPoolExecutor(6) as ex: R=dict(zip(HK,ex.map(lambda k:quant(p[k],st[f'{l}.{HK[k]}'] if wt else None,G),HK)))
        np.savez(f'q/{l}.npz',**{f'{k}{j}':a for k,r in R.items() for j,a in enumerate(r)},**{k:p[k] for k in ref.N})
        for k in HK: p[k]=deq(*R[k],G)
        p=ref.dev(p)
        for i in use: X[i]=ref.step(X[i],p,ref.rope(np.arange(len(S[i]))))
        if l%8==7: print(l,'%.0fs'%(time.time()-t0),flush=True)
    r=np.load('ref.npz'); z,T=logits(X,use); L=lsm(z); A=r['L'].astype('f4')
    print('量化 G=%d 加权=%s: 译文 NLL %.4f  KL %.4f  与原模型 top1 一致 %.4f'%(G,wt,-L[np.arange(len(T)),T].mean(),(np.exp(A)*(A-L)).sum(-1).mean(),(L.argmax(-1)==A.argmax(-1)).mean()))
