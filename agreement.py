"""Recompute the paired agreement scores from contrasts and fit the held-out covariance model."""
import itertools as it
from pathlib import Path
import numpy as np
import pandas as pd
from covariance import covariances,estimate,basic
from threadpoolctl import threadpool_limits

root=Path(__file__).resolve().parent
derived=root/'derived'
out=root/'outputs'
pairs=np.array(list(it.combinations(range(5),2)))
i,j=np.array([(a,b) for a,b in it.combinations(range(10),2) if not set(pairs[a])&set(pairs[b])]).T
assert len(i)==15

def panel_sign(t):
    # The sum and mean have identical signs. Average over the nine class pairs.
    return np.sign(t[...,pairs[:,0],:,None]+t[...,pairs[:,1],None,:]).mean((-1,-2))

def agreement(u,v):
    # Ties score one half. Average both group assignments and all partitions.
    return 50+25*(u[...,i]*v[...,j]+u[...,j]*v[...,i]).mean(-1)

def refit(t,fold):
    K=covariances(t)[:,:,:5]
    predicted=np.zeros((len(fold),2))
    for f in range(5):
        tr=(fold!=f).astype(float)[None,:]
        moments=estimate(K,tr)
        # M1 uses the shifted-center ratio in both regions.
        pred=basic(moments)[0][0,...,1]
        predicted[fold==f]=pred.mean(0)*100
    return predicted

def run():
    out.mkdir(exist_ok=True)
    panel=pd.read_table(derived/'data/panel_metrics.tsv')
    archive=pd.read_table(derived/'data/activity_comparison.tsv').query("cell=='both'").set_index(['mode','metric'])['mean']
    folds=pd.read_table(derived/'folds.tsv').set_index('element_id').fold
    rows=[]
    for mode in ['published','cross','barcode_cross']:
        z=np.load(derived/(mode+'.npz'))
        ids=z['ids']
        np.testing.assert_array_equal(folds.loc[ids],z['fold'])
        ref=panel[panel['mode']==mode].set_index('element_id').loc[ids]
        records={}
        for feature,name in enumerate('GH'):
            if mode=='published':
                t=z['G'][:,:,:,:,1]-z['G'][:,:,:,:,0] if not feature else z['H_flank']
                s=panel_sign(t)
                a=agreement(s,s)
                valid=z['eligible']
                assert np.isfinite(a.transpose(0,2,1)[valid]).all()
                control=np.nanmean(np.where(valid[:,None,1:],a[:,:,1:],np.nan),-1)
            else:
                t=z['T'][...,feature]
                s=panel_sign(t)
                a=agreement(s[...,0,:],s[...,1,:]).mean(-1)
                control=a[:,:,1:].mean(-1)
            anchor=a[:,:,0]
            if not feature:
                np.testing.assert_allclose(anchor,ref[['true_H','true_K']],atol=1e-7)
                np.testing.assert_allclose(control,ref[['pseudo_H','pseudo_K']],atol=1e-7)
                if mode=='cross':
                    pred=refit(t,z['fold'])
                    cal=pd.read_table(derived/'data/calibration.tsv').query("measure=='G' and mode=='cross' and model=='M1'").set_index('metric').estimate
                    np.testing.assert_allclose(pred.mean(0),cal[['pred_true','pred_pseudo']],atol=1e-7)
                    print('M1 held-out prediction, pp',np.round(pred.mean(0),5),round(float((pred[:,0]-pred[:,1]).mean()),5))
                    pd.DataFrame(dict(element_id=ids,fold=z['fold'],variant=pred[:,0],shifted=pred[:,1])).to_csv(out/'M1.csv',index=False)
            records[name+'_anchor']=anchor.mean(1)
            records[name+'_control']=control.mean(1)
            records[name+'_gap']=(anchor-control).mean(1)
        records['G_minus_H']=records['G_gap']-records['H_gap']
        for key,val in records.items():
            np.testing.assert_allclose(val.mean(),archive.loc[mode,key],atol=1e-7)
        rows.append(pd.DataFrame(dict(mode=mode,element_id=ids,fold=z['fold'],**records)))
        print(mode,len(ids),'G and H differences, pp',*[round(float(records[x+'_gap'].mean()),5) for x in 'GH'])
    pd.concat(rows).to_csv(out/'agreement.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
