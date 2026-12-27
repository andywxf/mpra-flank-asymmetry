"""Independent reduced TERT design. Use the two primary replicates."""
from pathlib import Path
import numpy as np
import pandas as pd
base=Path(__file__).resolve().parent
t=pd.read_table(base/'derived/TERT.tsv')
def gap(a,b):
    # Each of the three partitions pairs distance 2 with one of distances 3 to 5.
    signs=[]
    for j in [1,2,3]:
        u=a[:,0]+a[:,j]
        v=b[:,[i for i in [1,2,3] if i!=j]].sum(1)
        signs.append(50+50*np.sign(u)*np.sign(v))
    l,c,r=np.mean(signs,axis=0)
    return c-(l+r)/2
rows=[]
for group,ref in [('TERT-GBM',[200/3,25]),('TERT-HEK',[-50/3,50/3])]:
    table=t[t.group==group].pivot(index=['rep','center'],columns='distance',values='T_right_minus_left')
    assert table.columns.tolist()==[2,3,4,5]
    a,b=table.loc[pd.MultiIndex.from_product([[1,2],[239,254,269]])].values.reshape(2,3,4)
    x=(a+b)/2
    y=[gap(x,x),(gap(a,b)+gap(b,a))/2]
    np.testing.assert_allclose(y,ref)
    print(group,'pooled and cross-repeat differences, pp',np.round(y,4))
    rows.append([group,*y])
(base/'outputs').mkdir(exist_ok=True)
pd.DataFrame(rows,columns=['group','pooled_pp','cross_repeat_pp']).to_csv(base/'outputs/TERT.csv',index=False)
