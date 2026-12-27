from pathlib import Path
import hashlib, json
import pandas as pd,numpy as np
base=Path(__file__).resolve().parent
src=exp=base/'derived'
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
meta=json.loads((src/'plot_hashes.json').read_text())
assert all(sha(src/'data'/k)==v for k,v in meta.items())
def tab(k,folder=src/'data'):return pd.read_table(folder/(k+'.tsv'))
m=tab('panel_metrics')
assert not m.duplicated(['mode','element_id']).any()
out={'tsv_files':len(meta)}
np.testing.assert_allclose(m.delta,(m.true_H+m.true_K-m.pseudo_H-m.pseudo_K)/2,atol=1e-8)
s=m.pivot(index='element_id',columns='mode',values='delta')[['published','cross','barcode_cross']]
out['n']=s.count().tolist();out['delta']=s.mean().tolist();out['matched']=s.dropna().mean().tolist()
raw=s.published.to_numpy()
out['summary']=[float(np.median(raw)),int((raw>0).sum())]
out['interval']=np.quantile(np.random.default_rng(42).choice(raw,(10000,113)).mean(1),[.025,.975]).tolist()
t=tab('mirror_supplement',src)
assert (t.center+t.anchor==200).all()
parents=t.groupby('parent').delta.mean()
out['mirror']=[len(t),len(parents),int((parents>0).sum()),float(parents.mean()),float(t.delta.mean())]
a=tab('activity_comparison').query("cell=='both'").pivot(index='mode',columns='metric',values='mean')
np.testing.assert_allclose(a.G_gap-a.H_gap,a.G_minus_H,atol=1e-8)
out['G-H']=a.G_minus_H.to_dict()
z=tab('calibration').query("measure=='G' and mode=='cross' and model=='M1'").set_index('metric').estimate
out['M1']=[z.obs_true-z.obs_pseudo,z.pred_true-z.pred_pseudo,z.gap_residual]
assert np.isclose(out['M1'][0]-out['M1'][1],z.gap_residual)
fd=tab('folds',exp)
assert set(fd.element_id)==set(s.index) and fd.element_id.is_unique
for j in range(5): assert np.array_equal(fd['inner_'+str(j)]==-1,fd.fold==j)
p=tab('performance').pivot(index='element_id',columns='model',values='mse').loc[fd.element_id]
gain=p.reference-p.P4
out['P4']=[p.reference.mean(),p.P4.mean(),gain.mean(),100*gain.mean()/p.reference.mean(),int((gain>0).sum()),gain.nsmallest(108).mean()]
out['fold_gains']=gain.groupby(fd.fold.values).mean().tolist()
masks=tab('masks',exp).query("task=='A' and budget==6")
for row in masks.itertuples():
 O,T=[set(map(int,t.split(','))) for t in (row.observed,row.targets)]
 assert len(O)==6 and len(T)==12 and {i//6 for i in O}.isdisjoint({i//6 for i in T})
assert len(masks)==270
sel=tab('selection',exp).query("task=='A' and budget==6")
out['selected']=sel[sel.reference].model.tolist()
assert out['selected']==['P3']*5
rng=np.random.default_rng(42);b=np.zeros(10000)
for j in range(5):
 v=fd.fold==j;n=int(v.sum())
 b+=rng.multinomial(n,np.ones(n)/n,10000)@gain.to_numpy()[v]
 rng.permutation(np.where(~v)[0])
out['p4_interval']=np.quantile(b/113,[.025,.975]).tolist()
assert np.allclose(out['p4_interval'],[.01406,.03657],atol=.000005)

assert np.allclose(out['interval'],[5.27,11.59],atol=.005)
assert abs(out['P4'][3]-5.56)<.005 and abs(out['mirror'][3]-21.65)<.005
(base/'outputs').mkdir(exist_ok=True)
(base/'outputs/audit.json').write_text(json.dumps(out,indent=2))
print('Archive checks passed. 95% bootstrap interval (pp):',out['interval'])
