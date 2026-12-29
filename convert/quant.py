import numpy as np
def quant(W,h=None,G=8,bins=2048,it=25):
    """每行先除以自身尺度，再每 G 行共用 16 级非均匀 LUT（加权 k-means，直方图上做）。返回 idx, lut, scale"""
    O,I=W.shape; h=np.ones(I,'f4') if h is None else (h/h.mean()).astype('f4')+1e-3
    s=np.sqrt((W*W).mean(1))+1e-12; X=W/s[:,None]; ng=O//G
    lim=np.abs(X).reshape(ng,-1).max(1); w=np.empty((ng,bins),'f8')
    for g in range(ng):
        b=((X[g*G:(g+1)*G]/lim[g]+1)*(bins/2)).astype(np.int32).clip(0,bins-1)
        w[g]=np.bincount(b.ravel(),np.broadcast_to(h,(G,I)).ravel(),bins)
    c=(np.arange(bins)+.5)/(bins/2)-1; cw=np.concatenate([np.zeros((ng,1)),w.cumsum(1)],1); cx=np.concatenate([np.zeros((ng,1)),(w*c).cumsum(1)],1)
    q=(np.arange(16)+.5)/16; L=np.stack([c[np.minimum(np.searchsorted(cw[g,1:],q*cw[g,-1]),bins-1)] for g in range(ng)])
    L[:,0]=np.minimum(L[:,0],-.6); L[:,-1]=np.maximum(L[:,-1],.6)
    for _ in range(it):
        e=np.concatenate([np.zeros((ng,1),int),(((L[:,1:]+L[:,:-1])/2+1)*(bins/2)).round().astype(int).clip(0,bins),np.full((ng,1),bins)],1)
        n=np.diff(np.take_along_axis(cw,e,1),axis=1); m=np.diff(np.take_along_axis(cx,e,1),axis=1); L=np.sort(np.where(n>0,m/np.maximum(n,1e-9),L),1)
    L=(L*lim[:,None]).astype('f4'); idx=np.empty((O,I),np.uint8)
    for g in range(ng):
        x=X[g*G:(g+1)*G]; idx[g*G:(g+1)*G]=np.searchsorted((L[g,1:]+L[g,:-1])/2,x.ravel()).reshape(x.shape)
        Q=L[g][idx[g*G:(g+1)*G]]; s[g*G:(g+1)*G]*=((x*Q)@h)/((Q*Q)@h)
    return idx,L.astype('f2'),s.astype('f4')
def deq(idx,L,s,G=8):
    return np.stack([L[i//G][idx[i]]*s[i] for i in range(len(idx))]).astype('f4')
if __name__=='__main__':
    import time
    r=np.random.default_rng(0); W=(r.standard_normal((4096,4096))*r.lognormal(0,.3,(4096,1))*.02).astype('f4')
    t=time.time(); q=quant(W); D=deq(*q); print('%.1fs'%(time.time()-t),'SNR %.2f dB'%(10*np.log10((W**2).sum()/((W-D)**2).sum())))
