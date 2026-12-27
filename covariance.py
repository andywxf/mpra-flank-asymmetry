"""Empirical covariance and sign agreement models."""
import numpy as np
def gram(x,y):
    # n, centers, splits, 5,3. Preserve center, class, distance and split-specific means.
    a=x.reshape(len(x),-1);b=y.reshape(len(y),-1)
    return (a@b.T)/a.shape[1]
def kernels(t):
    # exact resampling via bilinear forms. 5 core scalar moments and 19 for M3
    a,b=t[:,:,:,0],t[:,:,:,1]
    def avg(x,y):return gram(x,y)
    same=avg(a,b);c10=(3*avg(a.mean(-1),b.mean(-1))-same)/2
    c00=(15*avg(a.mean((-2,-1)),b.mean((-2,-1)))-3*avg(a.mean(-1),b.mean(-1))-5*avg(a.mean(-2),b.mean(-2))+same)/8
    result=[same,c10,c00,avg(a,a),avg(b,b)]
    for aa,bb in [(a,a),(b,b),(a,b)]:
        for i in range(5):
            xx,yy=aa[...,i,:],bb[...,i,:]
            k=avg(xx,yy)
            result.append(k if aa is bb else (3*avg(xx.mean(-1),yy.mean(-1))-k)/2)
    for lag in range(1,5):
        def f(x,y):
            return (3*avg(x.mean(-1),y.mean(-1))-avg(x,y))/2
        result.append(.5*(f(a[...,:-lag,:],b[...,lag:,:])+f(b[...,:-lag,:],a[...,lag:,:])))
    K=np.stack(result)
    return (K+K.swapaxes(-1,-2))/2
def covariances(t):
    # 2 cells x 2 types x moments x n x n
    return np.stack([[kernels(t[:,cell,sl]) for sl in [slice(0,1),slice(1,None)]] for cell in range(2)])
def estimate(K,w):
    n=w.sum(1)
    # trace(diag(w)K) - w' K w/n
    di=K.diagonal(axis1=-2,axis2=-1)
    q=di@w.T
    sq=np.einsum('...ij,ij->...i',w@K,w)
    return np.moveaxis((q-sq/n)/(n-1),-1,0)
def params(m):
    S,X,D,U,V=np.moveaxis(m[...,:5],-1,0)
    return S,X,D,U,V
def valid(m):
    S,X,D,U,V=params(m)
    return (X>.005)&(U>0)&(V>0)&np.isfinite(D)&(S>0)
def basic(m):
    S,X,D,U,V=params(m)
    ratio=np.divide(D,X,out=np.full_like(D,np.nan),where=X>.005)
    r=np.stack([np.zeros_like(D),np.broadcast_to(ratio[...,1:],D.shape),ratio],-1)
    cap=np.minimum(np.minimum(U,V),np.maximum(S,0))
    # Store all unconstrained estimates. For prediction, use nonnegative variance component fits.
    cc=np.minimum(np.maximum(X,0),cap)
    C=cc[...,None]*np.clip(r,0,1)
    rho=2*C/np.sqrt((U[...,None]+C)*(V[...,None]+C))
    ok=valid(m)
    pred=.5+np.arcsin(np.clip(rho,-1,1))/np.pi
    pred[...,1:]=np.where(ok.all((1,2))[:,None,None,None],pred[...,1:],np.nan)
    return pred,C,ratio,cc
