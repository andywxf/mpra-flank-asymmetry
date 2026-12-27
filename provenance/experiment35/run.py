from pathlib import Path
import numpy as np,pandas as pd,itertools as it,hashlib,json,sys,platform
from threadpoolctl import threadpool_limits
threadpool_limits(1)
P=Path(__file__).resolve().parent;R=P.parent
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(name,rows):
 pd.DataFrame(rows).to_csv(P/(name+'.tsv'),sep='\t',index=False,float_format='%.11g')
def main():
 files=json.loads((R/'experiment29_31/freeze.json').read_text(encoding='utf8'))['files'];inputs={}
 def read(k,**kw):
  inputs[k]=sha(R/k);assert files[k]==inputs[k]
  return pd.read_table(R/k,**kw)
 e=read('experiment19_22/elements.tsv').sort_values('element_id');ids=e.element_id.values;fold=e.fold.values
 cells=['HEPG2','K562'];ix=pd.MultiIndex.from_product
 b=read('experiment7_v2/7B_predictions.tsv').query("cohort=='matched' and bin==0").set_index(['element_id','cell_type']).loc[ix([ids,cells])]
 keys=['element_id','cell_type','offset','k']
 a=read('experiment19_22/activities.tsv.gz',usecols=keys+['A','R']).set_index(keys)
 x=a.loc[ix([ids,cells,[i*j for i in range(1,6) for j in [-1,1]],[1,2,3]])]
 g=(x.A-x.R).values.reshape(113,2,30)
 assert a.index.is_unique and len(a)==136052 and np.allclose(g.mean(2).ravel(),b.N) and np.array_equal(b.fold_id,np.repeat(fold,2))
 X=np.concatenate([g,b.external.values.reshape(113,2,1)],2)
 assert np.isfinite(X).all() and len(set(ids))==113
 rng=np.random.default_rng(42);W=np.zeros((10000,113));inner={}
 for f in range(5):
  j=np.where(fold==f)[0];W[:,j]=rng.multinomial(len(j),np.ones(len(j))/len(j),10000)
  v=np.where(fold!=f)[0];ii=np.full(113,-1);ii[rng.permutation(v)]=np.arange(len(v))%3;inner[f]=ii
 save('folds',dict(element_id=ids,fold=fold,**{'inner_'+str(f):ii for f,ii in inner.items()}))
 model=['zero','parent','P0','P1_mean','P1_median','P2','P3','P4','P4_swap','P4_noB','reference']
 ridge=[.01,.1,1,10];alpha=[.02,.1,.35,.7]
 def fit(t):
  mu=t.mean(0);K=np.cov(t.T);D=K.copy()
  # Group average over simultaneous permutations of k on both sides, independently per distance.
  for j in range(5):
   i=slice(j*6,j*6+6);z=D[i,i].reshape(2,3,2,3)
   diag=np.trace(z,axis1=1,axis2=3)/3;off=(z.sum((1,3))-3*diag)/6
   D[i,:]=D[i,:].reshape(2,3,31).mean(1).repeat(3,0);D[:,i]=D[i,:].T
   D[i,i]=(off[:,None,:,None]+(diag-off)[:,None,:,None]*np.eye(3)[None,:,None,:]).reshape(6,6)
  S=D.copy()
  for j in range(5):
   perm=np.arange(31);perm[j*6:j*6+6]=np.roll(perm[j*6:j*6+6],3)
   S=(S+S[perm][:,perm])/2
  assert min(np.linalg.eigvalsh(M).min() for M in [K,D,S])>-1e-8
  return mu,K,D,S
 def predict(m,raw,O,T,choice=None):
  mu,K,D,S=m
  y=raw[:,O];one=np.ones((len(raw),*T.shape))
  out=dict(zero=[0*one],parent=[raw[:,30,None,None]*one],P0=[mu[T]*one],P1_mean=[y.mean(2,keepdims=True)*one],P1_median=[np.median(y,2,keepdims=True)*one])
  def settings(key,opts):
   return opts if choice is None else [opts[choice[key]]]
  out['P2']=[]
  for side,power in settings('P2',list(it.product([0,1],[1,2]))):
   w=(.25+abs(T[:,:,None]//6-O[:,None,:]//6))**(-power)
   if side:w*=T[:,:,None]//3%2==O[:,None,:]//3%2
   out['P2'].append(np.einsum('nmi,mti->nmt',y,w/w.sum(2,keepdims=True)))
  for key,M in [('P3',K),('P4',D),('P4_swap',S),('P4_noB',D)]:
   o=O if key=='P4_noB' else np.column_stack([O,np.full(len(O),30)])
   v=M[o[:,:,None],o[:,None,:]];u=M[o[:,:,None],T[:,None,:]]
   out[key]=[]
   for h in settings(key,ridge if key=='P3' else alpha):
    if key=='P3':A=v+h*np.trace(v,axis1=1,axis2=2)[:,None,None]/o.shape[1]*np.eye(o.shape[1])
    else:A=v+np.eye(o.shape[1])*v*h/(1-h)
    beta=np.linalg.solve(A,u)
    out[key].append(mu[T]+np.einsum('nmi,mit->nmt',raw[:,o]-mu[o],beta))
  return out
 metrics=[];per=[];gains=[];selection=[];masks=[];budgets=[];npz=dict(ids=np.array(list(ids),dtype="U"),fold=fold,models=model,cell=cells,X=X)
 fits={}
 for f in range(5):
  for i in [-1,0,1,2]:
   test=(fold==f) if i<0 else (inner[f]==i)
   train=(fold!=f)&~test
   fits[f,i]=test,[fit(X[train,c]) for c in [0,1]]
 for task,q in it.product('AB',range(1,5)):
  budget=2*q;tag=task+str(budget);obs=[];target=[]
  for ds in it.combinations(range(5),q):
   for cats in it.product(range(3),repeat=q):
    o=[6*d+s+k for d,k in zip(ds,cats) for s in [0,3]]
    z=[i for i in range(30) if ((i//6 in ds)==(task=='B')) and i not in o]
    assert set(o).isdisjoint(z)
    obs.append(o);target.append(z);masks.append(dict(task=task,budget=budget,mask=len(obs)-1,observed=','.join(map(str,o)),targets=','.join(map(str,z))))
  O,T=np.array(obs),np.array(target);assert np.ptp(np.bincount(T.ravel()))==0
  budgets.append(dict(task=task,budget=budget,constructs=budget*2,parent_constructs=2,barcodes='existing libraries; no prospective depth assumed',masks=len(O),targets=len(z)))
  pred=np.full((113,2,len(model),*T.shape),np.nan)
  for f in range(5):
   loss={}
   for i in [0,1,2]:
    test,mm=fits[f,i]
    for c in [0,1]:
     raw=X[test,c];truth=raw[:,T]
     for key,arr in predict(mm[c],raw,O,T).items():
      loss[key]=loss.get(key,0)+np.array([np.square(u-truth).sum() for u in arr])
   choice={k:int(np.argmin(v)) for k,v in loss.items()}
   ref=min(model[:7],key=lambda k:loss[k].min())
   for k,vals in loss.items():
    for l,v in enumerate(vals):selection.append(dict(task=task,budget=budget,fold=f,model=k,option=l,mse=v/((fold!=f).sum()*2*T.size),selected=l==choice[k],reference=k==ref and l==choice[k]))
   test,mm=fits[f,-1]
   for c in [0,1]:
    out=predict(mm[c],X[test,c],O,T,choice);out['reference']=out[ref]
    for j,k in enumerate(model):pred[test,c,j]=out[k][0]
  assert np.isfinite(pred).all()
  npz[tag+'_O']=O;npz[tag+'_T']=T;npz[tag]=pred.astype('float32')
  y=X[:,:,T][:,:,None];err=pred-y
  mse,mae,acc=[a.mean((1,3,4)) for a in [err**2,abs(err),np.where(pred*y==0,.5,pred*y>0)]]
  for j,k in enumerate(model):
   metrics.append(dict(task=task,budget=budget,model=k,mse=mse[:,j].mean(),mae=mae[:,j].mean(),sign=acc[:,j].mean()))
   for n,id in enumerate(ids):per.append(dict(task=task,budget=budget,model=k,element_id=id,fold=fold[n],mse=mse[n,j],mae=mae[n,j],sign=acc[n,j]))
   if k=='P4':continue
   d=mse[:,7]-mse[:,j];lo,hi=np.quantile(W@d/113,[.025,.975]);gain=-100*d.mean()/mse[:,j].mean()
   fs=[d[fold==f].mean() for f in range(5)];nf=sum(x<0 for x in fs)
   gains.append(dict(task=task,budget=budget,reference=k,diff=d.mean(),lo=lo,hi=hi,gain_pct=gain,improved=sum(d<0),fold_wins=nf,passes=gain>=3 and hi<0 and nf>=3,**{'fold'+str(i):x for i,x in enumerate(fs)}))
  print(tag,len(O),round(gain,3),nf,flush=True)
 for k,r in zip(['measurement_budget','masks','selection','baseline_metrics','per_element','paired_gain'],[budgets,masks,selection,metrics,per,gains]):save(k,r)
 np.savez_compressed(P/'prediction_oof.npz',**npz)
 save('prediction_oof',[dict(task=r['task'],budget=r['budget'],element_id=id,fold=fold[j],array=r['task']+str(r['budget']),index=j) for r in budgets for j,id in enumerate(ids)])
 save('ablation',[r for r in gains if r['reference'].startswith('P4')])
 (P/'inputs.json').write_text(json.dumps(dict(inputs=inputs,python=platform.python_version(),seed=42,protocol=sha(P/'protocol.md'),script=sha(Path(__file__))),indent=2))
if __name__=='__main__':main()
