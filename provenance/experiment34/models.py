"""34B/C. Empirical two-group covariance, element-isolated sign-probability prediction."""
from shared import *
from scipy.special import roots_jacobi,ndtr
from numpy.polynomial.legendre import leggauss
pairs=pair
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
def bivar(a,b,r):
    # P[same sign] for shifted normals using Plackett's integral, standardized thresholds -a,-b.
    p=ndtr(a)*ndtr(b)+ndtr(-a)*ndtr(-b)
    nd,w=leggauss(12)
    for u,z in zip(nd,w):
        t=.5*(u+1)*r
        p+=z*r/(2*np.pi)*np.exp(-(a*a+b*b-2*t*a*b)/(2*(1-t*t)))/np.sqrt(1-t*t)
    return p
def robust(m):
    # Fixed shrinkage from experiment 29. Two independent t5 scale mixtures.
    S,X,D,U,V=params(m)
    A=.75*m[...,5:10]+.25*U[...,None];B=.75*m[...,10:15]+.25*V[...,None]
    H=.75*m[...,15:20]+.25*X[...,None]
    cd=np.clip(H,0,np.minimum(A,B))
    lag=m[:,:,1,20:24]/np.where(X[:,:,1:]>.005,X[:,:,1:],np.nan)
    lag=np.where(np.isfinite(lag),lag,0)
    corr=np.concatenate([np.ones_like(lag[...,:1]),lag],axis=2)[...,np.abs(np.subtract.outer(np.arange(5),np.arange(5)))]
    mineig=np.linalg.eigvalsh(corr)[...,0]
    factor=np.minimum(1.,.99999/np.maximum(1-mineig,1e-12))
    corr=corr*factor[...,None,None]+np.eye(5)*(1-factor[...,None,None])
    cov=corr[:,:,None]*np.sqrt(cd[...,None]*cd[...,None,:])
    add=np.eye(5)[pair].sum(1)
    ch=add@cov@add.T
    nc=ch[...,i1,i2];common=ch.diagonal(axis1=-2,axis2=-1)
    ea=(A-cd)@add.T;eb=(B-cd)@add.T
    z,w=roots_jacobi(9,1.5,1.5);w=w/w.sum()
    pred=np.zeros_like(nc)
    for k,p in zip(z,w):
        a=common*(1-k)+ea*(1+k);b=common*(1-k)+eb*(1+k)
        for i,j in [(i1,i2),(i2,i1)]:
            rho=nc*(1-k)/np.sqrt(a[...,i]*b[...,j])
            pred+=p*(.5+np.arcsin(np.clip(rho,-1,1))/np.pi)*.5
    pred[~valid(m).all((1,2))]=np.nan
    return pred,factor,np.any(abs(H-cd)>1e-12,axis=(1,2,3))
def shift_cdf(t,train,m,C):
    # Nonzero means per physical center/coordinate and group. Average direction probabilities, not thresholds.
    mu=t[train].mean((0,3)) # cell, center, group, distance, class
    x=np.arange(3)
    ind=pair*3
    def panel(u):
        return ((u[...,pair[:,0],:,None]+u[...,pair[:,1],None,:])*.5).reshape(2,7,10,9)
    s=panel(mu[:,:,0]);h=panel(mu[:,:,1])
    _,_,_,a,b=params(m)
    def expand(x):return x[:,[0]+[1]*6,None,None,None]
    c=expand(C)
    sa=np.sqrt((expand(a)+c)/2);sb=np.sqrt((expand(b)+c)/2)
    rho=c/sa/sb
    return .5*(bivar(s[:,:,i1,:,None]/sa,h[:,:,i2,None,:]/sb,rho)+bivar(h[:,:,i1,:,None]/sb,s[:,:,i2,None,:]/sa,rho))
def part_y(t):
    # Actual labels, ties and elementary moments averaged over both orientations and splits.
    x=t[...,pair[:,0],:,None]+t[...,pair[:,1],None,:]
    z=np.sign(x).mean((-1,-2))
    v=(x!=0).mean((-1,-2))
    def calc(u):
        a,b=u[...,0,:],u[...,1,:]
        return ((a[...,i1]*b[...,i2]+b[...,i1]*a[...,i2])*.5).mean(3)
    y=.5+.5*calc(z);ties=1-calc(v)
    return types(y),types(ties)
def cdf_brier(t,p):
    # nonzero-mean prediction varies by elementary comparison. p dimension 2x7x15x9x9.
    x=t[...,pair[:,0],:,None]+t[...,pair[:,1],None,:]
    x=np.sign(x.reshape(*x.shape[:-2],9))
    a,b=x[:,:,:,:,0],x[:,:,:,:,1]
    # E[(p-.5-.5*s)^2] with s=sign product
    sq=(p-.5)**2
    def prod(u,v,w):
        return np.einsum('nczspa,czpab,nczspb->ncz',u,w,v,optimize=True)/(u.shape[3]*1215)
    val=sq.mean((-1,-2,-3))[None]
    for u,v in [(a,b),(b,a)]:
        l,r=u[...,i1,:],v[...,i2,:]
        val=val-.5*prod(l,r,p-.5)+.125*prod(abs(l),abs(r),np.ones_like(p))
    return types(val)
def specificity(t,fold,mode,info0):
    # OOF orthogonalization against a limited, specified shared-activity baseline
    x=tab(checked(R/'experiment7_v2/7B_predictions.tsv')).query("cohort=='matched' and bin==0")
    x=x.set_index(['element_id','cell_type']).loc[pd.MultiIndex.from_product([info0.element_id,cells])]
    assert np.array_equal(x.fold_id.to_numpy().reshape(-1,2),np.repeat(fold[:,None],2,1))
    sign=-np.sign(x.external.to_numpy().reshape(-1,2))
    a,b=t[...,0],t[...,1]
    z=np.zeros_like(a);params_out=[]
    for f in range(5):
        test=fold==f
        for c in range(2):
            for u,sl in enumerate([slice(0,1),slice(1,None)]):
                # Side differences have no intercept in this sign-symmetric nuisance model.
                g=a[:,c,sl].reshape(len(a),-1);h=b[:,c,sl].reshape(len(a),-1)
                d=np.column_stack([np.ones(len(a)),sign[:,c]])
                m=(d[~test].T*(h[~test]**2).sum(1))@d[~test]
                rhs=d[~test].T@(h[~test]*g[~test]).sum(1)
                beta=np.linalg.solve(m,rhs)
                z[test,c,sl]=(g[test]-(d[test]@beta)[:,None]*h[test]).reshape(z[test,c,sl].shape)
                params_out.append([mode,f,c,u,*beta])
    old=delta(score(a));new=delta(score(z))
    info=pd.DataFrame(dict(mode=mode,element_id=info0.element_id.values,fold=fold,original=old,residual=new,change=new-old))
    save('nuisance_'+mode,info)
    return [dict(mode=mode,metric=name,**summarize(v,fold)) for name,v in [('OOF_residual',new),('residual_minus_original',new-old)]],params_out
