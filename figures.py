"""Render the five manuscript figures from archived summaries."""
from pathlib import Path
import hashlib, json
import matplotlib as mpl
mpl.use('Agg')
import numpy as np, pandas as pd, seaborn as sns, scienceplots
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as Curve
from matplotlib.lines import Line2D
from functools import lru_cache
P=Path(__file__).resolve().parent
src=P/'derived'
P=P/'outputs'
P.mkdir(exist_ok=True)
for k,v in json.loads((src/'plot_hashes.json').read_text()).items():
 assert hashlib.sha256((src/'data'/k).read_bytes()).hexdigest()==v,k
@lru_cache(None)
def read(name):return pd.read_table(src/'data'/(name+'.tsv'))
for sub in ['pdf','png','preview']:(P/sub).mkdir(exist_ok=True)
# All panels share one palette and mark vocabulary.
ink='#1E2D44';indigo='#40558D';rust='#B34430';slate='#51617A';faint='#ACB9CC';line='#DBE2EC';pale='#EDF1F8';white='#FFFFFF'
variant,control=rust,indigo
plt.style.use(['science','no-latex'])
sns.set_theme(style='white',context='paper',font='Arial')
mpl.rcParams.update({'savefig.bbox':None,'font.size':9,'text.usetex':False,'xtick.top':False,'ytick.right':False,'xtick.minor.visible':False,'ytick.minor.visible':False,'xtick.direction':'out','xtick.bottom':False,'ytick.left':False,'xtick.color':slate,'ytick.color':slate,'text.color':ink,'axes.labelsize':9,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'axes.grid':False,'pdf.fonttype':42,'axes.labelcolor':ink,'axes.unicode_minus':True})
W=468
def init(h):
 global f,H
 H=h;f=plt.figure(figsize=(W/72,h/72),dpi=144)
def pt(x,y):return x/W,1-y/H
def txt(x,y,s,color=ink,sz=9,weight=False,ha='center',**kw):
 return f.text(*pt(x,y),s,va='center',ha=ha,color=color,fontsize=sz,weight='bold' if weight else 'normal',**kw)
def rule(x,y,X,Y,c=line,lw=.65,ls='-',z=1):
 f.add_artist(Line2D([x/W,X/W],[1-y/H,1-Y/H],lw=lw,ls=ls,c=c,zorder=z,transform=f.transFigure,solid_capstyle='round'))
def dot(x,y,col,ms=5,marker='o',hollow=False,z=4):
 f.add_artist(Line2D([x/W],[1-y/H],ls='',marker=marker,ms=ms,mfc='white' if hollow else col,mec=col,mew=1.15,zorder=z,transform=f.transFigure))
def title(x,y,label,s):
 txt(x,y,label,ink,12,True,'left');txt(x+18,y,s,ink,10.5,True,'left')
def fmt(x,n=2,plus=False):return (('+' if x>0 and plus else '')+f'{x:.{n}f}').replace('-','−')
def ax(x,y,w,h):
 a=f.add_axes([x/W,1-(y+h)/H,w/W,h/H]);sns.despine(ax=a,left=True,bottom=True);a.set_axisbelow(True)
 a.tick_params(axis='both',pad=2,length=0)
 return a
def save(n):
 f.canvas.draw();r=f.canvas.get_renderer()
 seen_text=[]
 for t in f.findobj(mpl.text.Text):
  if not t.get_visible() or not t.get_text():continue
  b=t.get_window_extent(r)
  if not b.width: continue
  assert 8<=t.get_fontsize()<=12
  for prev,b2 in seen_text:
   if b.overlaps(b2) and min(b.x1,b2.x1)-max(b.x0,b2.x0)>1 and min(b.y1,b2.y1)-max(b.y0,b2.y0)>1: print('Check text',n,prev,t.get_text())
  seen_text.append((t.get_text(),b))
  if b.x0<-.5 or b.y0<-.5 or b.x1>W*2+.5 or b.y1>H*2+.5:print('Check bounds',n,t.get_text())
 for ext,dp in [('pdf',600),('png',420),('preview',140)]:
  f.savefig(P/ext/('Fig'+str(n)+('.pdf' if ext=='pdf' else '.png')),dpi=dp)
 plt.close(f)
# 1. A single real calculation, each arc is a symmetric pair.
e=read('example');g=e.pivot(index='k',columns='offset',values='G')
T=np.column_stack([g[j]-g[-j] for j in range(1,6)])
d=read('HEPG2').sort_values('element_id').iloc[56]
assert (e.element_id==d.element_id).all() and np.allclose(T.T.ravel(),d.iloc[1:].to_numpy(float))
init(178)
txt(183,11,'Position relative to the variant (bp)',ink,10,True)
txt(362,11,'Mean T',ink,10,True);txt(433,11,'Larger G',ink,10,True)
def loc(i):return 183+25*i
for i in range(-5,6):txt(loc(i),30,fmt(i,0,True),variant if i==0 else slate,9,i==0)
rule(183,40,183,156,faint,.7,(0,(2,3)))
for j,(a,b,c) in enumerate([(1,4,indigo),(2,5,indigo)]):
 y=84+65*j
 txt(1,y,f'Set {j+1}',c,9.5,True,'left')
 rule(loc(-5)-4,y,loc(5)+4,y,faint,1)
 for k,h in [(a,18),(b,40)]:
  l,r=loc(-k),loc(k)
  v=[pt(l,y),pt(l,y-h*1.28),pt(r,y-h*1.28),pt(r,y)]
  f.add_artist(PathPatch(Curve(v,[1,4,4,4]),transform=f.transFigure,ec=c,fc='none',lw=1.15,zorder=2))
  txt(183,y-.96*h,fmt(T[0,k-1],3,True),c,9,True,bbox=dict(fc='white',pad=1.2,ec='none'))
 for i in range(-5,6):
  used=abs(i) in [a,b]
  dot(loc(i),y,variant if i==0 else c if used else faint,5.2 if i==0 or used else 3.2,'D' if not i else ('s' if j and used else 'o'),not used and i!=0)
 avg=T[0,[a-1,b-1]].mean()
 assert round(avg,3)==[-.374,-.708][j]
 txt(362,y-7,fmt(avg,3),ink,11,True)
 txt(433,y-7,'Left' if avg<0 else 'Right',c,11,True)
txt(183,167,'Variant',variant,9,True)
save(1)
# Indigo for comparisons, terracotta for the focal estimate. Separate by shape as well.

def ci(x,y,est,lo,hi,c,mark='o',hw=3):
 assert lo<=est<=hi
 rule(x(lo),y,x(hi),y,c,1.4,z=2)
 for end in [lo,hi]:rule(x(end),y-hw,x(end),y+hw,c,.95,z=2)
 dot(x(est),y,c,5.1,mark,z=4)
def ticks(l,r,low,high,vals,y,Y):
 X=lambda v:l+(r-l)*(v-low)/(high-low)
 for v in vals:
  rule(X(v),y,X(v),Y,slate if v==0 else line,.75 if v==0 else .55,(0,(3,2)) if v==0 else '-')
  txt(X(v),Y+10,str(v).replace('-','−'),slate,8.5)
 return X
# 2. Center scan and all paired increments on complementary scales.
z=read('spatial_summary').query("panel=='single' and abs(offset)<=45").sort_values('offset')
u=read('panel_metrics').query("mode=='published'").sort_values('delta')
a0=read('activity_comparison').query("mode=='published' and cell=='both'").set_index('metric')['mean']
ctrl=a0.G_control;anchor=a0.G_anchor
assert np.allclose((u.true_H+u.true_K-u.pseudo_H-u.pseudo_K)/2,u.delta)
assert len(u)==113 and (u.delta>0).sum()==72 and np.isclose(z[z.offset==0].rate.iloc[0],anchor) and np.isclose(u.delta.mean(),anchor-ctrl)
init(437)
title(3,11,'A','Agreement by position in the fragment')
a=ax(48,31,402,97)
a.set(ylim=(49.5,64.8),xlim=(-47,47),xticks=np.arange(-45,46,15),yticks=[50,55,60],ylabel='Agreement (%)',xlabel='Scoring center relative to variant (bp)')
a.axhline(50,c=line,lw=.7)
a.axhline(ctrl,c=indigo,lw=.8,ls=(0,(4,3)))
for side in [-1,1]:
 w=z[z.offset*side>0]
 sns.lineplot(x=w.offset,y=w.rate,ax=a,color=indigo,lw=1.15,estimator=None,errorbar=None)
 for k in w.itertuples():
  a.plot(k.offset,k.rate,'o',ms=4.2,mfc=indigo if k.offset%15==0 else 'white',mec=indigo,mew=1,zorder=4)
a.plot([0,0],[ctrl,anchor],c=rust,lw=1.8,zorder=2)
a.plot(0,anchor,'D',color=rust,ms=6,zorder=4)
a.text(2.6,anchor,'Variant  '+fmt(anchor)+'%',va='center',weight='bold',color=rust,fontsize=9.5)
a.text(2.6,58.95,fmt(anchor-ctrl,2,True)+' pp',color=rust,weight='bold',fontsize=9.5,va='center')
a.text(-46.5,ctrl+1.75,'Shifted mean  '+fmt(ctrl)+'%',color=indigo,fontsize=9,va='center',bbox=dict(fc='white',ec='none',pad=.3))
title(3,180,'B','Change in agreement for each element')
b=ax(48,198,402,76)
b.set(xlim=(-.7,112.7),ylim=(-27,52),yticks=[-20,0,20,40],xticks=[],ylabel='Difference (pp)')
b.bar(np.arange(len(u)),u.delta,width=.86,color=np.where(u.delta>0,rust,indigo),edgecolor='none',linewidth=0)
b.axhline(0,color=ink,lw=.6)
b.text(2,39,'72 of 113 elements',fontsize=10,weight='bold',color=rust)
b.text(2,26,'show higher agreement at the variant',fontsize=9,color=ink)
txt(248,290,'Elements ranked by variant minus shifted agreement',ink,9)
title(3,317,'C','Agreement gain after separating measurements')
rows=read('activity_comparison').query("cell=='both' and metric=='G_gap'").set_index('mode').loc[['published','cross','barcode_cross']]
assert rows.n.tolist()==[113,111,102] and np.isclose(rows.iloc[0]['mean'],u.delta.mean())
X=ticks(173,353,0,12,[0,3,6,9,12],336,398)
txt(464,317,'pp (95% CI)',slate,9.6,True,'right')
for j,(label,r) in enumerate(zip(['Original','Separate replicates','Separate replicates + barcodes'],rows.itertuples())):
 y=346+21*j;c=rust if j==2 else indigo
 txt(6,y,label,ink,9.1,False,'left')
 txt(161,y,str(r.n),slate,9.5,False,'right')
 ci(X,y,r.mean,r.lo,r.hi,c,'D' if j==2 else 'o')
 txt(465,y,fmt(r.mean)+'  ('+fmt(r.lo)+'–'+fmt(r.hi)+')',c,10,j==2,'right')
txt(161,331,'n',slate,9.5,True,'right')
txt(263,425,'Variant minus shifted agreement (pp)',ink,8.8)
save(2)
# 3. Reflect the scoring window, then compare both sites within each parent.
m=read('mirror_parents');s=read('mirror_summary').set_index('test')
assert len(m)==11 and np.allclose(m.true-m.pseudo,m.delta) and (m.delta>0).sum()==10
assert np.allclose([m.true.mean(),m.pseudo.mean(),m.delta.mean()],s.loc[['true','pseudo','delta'],'mean'])
init(245)
l=104;r=364
rule(27,27,441,27,faint,1.15);rule(234,22,234,32,ink,1.1)
txt(234,11,'Fragment center',slate,9)
for x,label,c in [(l,'Variant',variant),(r,'Mirror',control)]:
 txt(x,11,label,c,10,True);rule(x-22,27,x+22,27,c,2.6)
 dot(x,27,c,6,'D' if x==l else 'o',x==r)
txt(234,43,'Equal distances from center',slate,8.8)
def yy(v):return 67+(100-v)*2.05
for v in [40,60,80,100]:
 rule(l-13,yy(v),r+13,yy(v),line,.55)
 txt(l-24,yy(v),str(v),slate,8.5,False,'right')
txt(33,yy(70),'Agreement (%)',ink,9,rotation=90)
for row in m.itertuples():
 c=faint if row.delta>0 else slate
 rule(l,yy(row.true),r,yy(row.pseudo),c,1.05,'-' if row.delta>0 else (0,(4,3)))
 dot(l,yy(row.true),variant,3.6,'D');dot(r,yy(row.pseudo),control,3.9,'o',True)
for x,v in [(l,m.true.mean()),(r,m.pseudo.mean())]:
 col=variant if x==l else control
 dot(x,yy(v),col,6.6,'D' if x==l else 'o',x==r,6)
 txt(x+(-10 if x==l else 10),yy(v),fmt(v)+'%',col,10,True,'right' if x==l else 'left',bbox=dict(fc='white',ec='none',pad=.4))
rule(l,yy(m.true.mean()),r,yy(m.pseudo.mean()),ink,2.1,z=5)
txt(234,226,'10 of 11 parents show higher agreement at the variant',ink,10.2,True)
save(3)

# 4. Separate paired ratio differences from held-out calibration and equivalence.
init(366)
title(3,11,'A','Which components increase at the variant?')
txt(465,11,'Difference (95% CI)',slate,9.6,True,'right')
rat=read('covariance_estimates').query("mode=='cross' and measure=='G'")
r0=rat.pivot(index='metric',columns='type',values='estimate')
z=rat.query("type=='diff'").set_index('metric')
X=ticks(170,322,-.2,.4,[-.2,0,.2,.4],27,102)
for j,(met,label,eq) in enumerate([('S_over_V','Repeatability','S / V'),('C10_over_S','Same-distance sharing','C10 / S'),('r','Cross-distance ratio','C00 / C10')]):
 y=39+25*j;c=indigo if j!=2 else rust
 txt(6,y,label,ink,9,False,'left')
 txt(156,y,eq,slate,9.3,False,'right')
 r=z.loc[met]
 assert np.isclose(r0.loc[met,'true']-r0.loc[met,'pseudo'],r.estimate)
 ci(X,y,r.estimate,r.lo,r.hi,c,'D' if j==2 else 'o')
 txt(465,y,fmt(r.estimate,3)+'  ('+fmt(r.lo,3)+' to '+fmt(r.hi,3)+')',c,10,False,'right')
txt(246,126,'Variant minus shifted ratio',ink,8.7)
title(3,152,'B','Held-out agreement with a shared ratio')
for x,c,name in [(335,rust,'Variant'),(397,indigo,'Shifted')]:
 dot(x,152,c,4.6,'D' if c==rust else 'o',c==indigo);txt(x+8,152,name,c,8.7,True,'left')
cal=read('calibration').query("mode=='cross' and measure=='G' and model=='M1'").set_index('metric')
X=ticks(137,427,50,65,[50,55,60,65],172,237)
for j,(key,label) in enumerate([('obs','Observed'),('pred','Predicted by M1')]):
 y=189+33*j
 txt(7,y,label,ink,9.4,False,'left')
 v0=cal.at[key+'_pseudo','estimate'];v1=cal.at[key+'_true','estimate']
 rule(X(v0),y,X(v1),y,faint,1.5)
 for k,(v,c) in enumerate([(v0,indigo),(v1,rust)]):
  dot(X(v),y,c,5,'D' if k else 'o',not k)
  txt(X(v)+(8 if k else -8),y,fmt(v)+'%',c,9,True,'left' if k else 'right',bbox=dict(fc=white,ec='none',pad=.45))
 txt((X(v0)+X(v1))/2,y-8,fmt(v1-v0,2,True)+' pp',ink,9.2,True)
txt(282,261,'Agreement (%)',ink,8.7)
title(3,286,'C','Observed minus predicted gain')
r=cal.loc['gap_residual']
assert np.isclose(cal.at['obs_true','estimate']-cal.at['obs_pseudo','estimate']-cal.at['pred_true','estimate']+cal.at['pred_pseudo','estimate'],r.estimate)
X=ticks(137,434,-4,5,[-4,-2,0,2,4],301,335)
f.add_artist(Rectangle(pt(X(-2),335),(X(2)-X(-2))/W,34/H,fc=pale,ec='none',zorder=0,transform=f.transFigure))
ci(X,324,r.estimate,r.lo90,r.hi90,indigo,'D')
for val in [r.lo90,r.estimate,r.hi90]:txt(X(val),309,fmt(val),rust if val>2 else ink,8.9,True)
txt(7,311,'M1 residual (pp)',ink,9.3,False,'left')
txt(7,327,'90% interval',slate,8.6,False,'left')
txt(465,286,'Shading marks ±2 pp',slate,8.7,False,'right')
save(4)
# 5. A schematic of an allowed mask, then held-out performance by measurement budget.
init(310)
title(3,11,'A','One way to sample six allelic contrasts')
for k in range(3):txt(66,61+16*k,'Class '+str(k+1),slate,8.8,False,'right')
def square(x,y,kind):
 c,edge=[('#E1E6EF','#E1E6EF'),(indigo,indigo),('white',rust)][kind]
 f.add_artist(Rectangle(pt(x-5,y+5),10/W,10/H,fc=c,ec=edge,lw=1.05,transform=f.transFigure,zorder=3))
seen={1:1,3:0,5:2};cases=[]
for i in range(-5,6):
 x=174+18*i
 if not i:
  dot(x,77,variant,5,'D');rule(x,51,x,102,faint,.65);txt(x,39,'0',variant,8.5,True);continue
 txt(x,39,fmt(i,0,True),slate,8.5)
 for k in range(3):
  case=2 if abs(i) not in seen else int(seen[abs(i)]==k)
  square(x,61+16*k,case);cases.append(case)
assert np.bincount(cases).tolist()==[12,6,12]
txt(174,112,'Distance from variant (bp)',slate,8.7)
for j,(kind,label,c) in enumerate([(1,'6 measured',indigo),(2,'12 to predict',rust),(0,'12 unused',slate)]):
 square(321,49+21*j,kind)
 txt(334,49+21*j,label,c,9.5,kind!=0,'left')
title(3,144,'B','Prediction gain at unmeasured distances')
z=read('paired_gain').query("task=='A' and reference=='reference'").set_index('budget').sort_index()
v=read('baseline_metrics').query("task=='A'").pivot(index='budget',columns='model',values='mse')
assert list(z.index)==[2,4,6,8] and np.allclose(v.P4-v.reference,z['diff'])
p=read('performance').pivot(index='element_id',columns='model',values='mse')
r=z.loc[6];gain=p.reference-p.P4
assert len(p)==113 and np.isclose(gain.mean(),-r['diff']) and (gain>0).sum()==r.improved==81 and r.fold_wins==5
assert np.isclose(100*gain.mean()/p.reference.mean(),r.gain_pct)
X=ticks(56,273,0,.04,[0,.01,.02,.03,.04],170,261)
txt(52,160,'Measured G',slate,8.7,True)
for j,(budget,t) in enumerate(z.iterrows()):
 y=182+22*j;main=budget==6;c=rust if main else indigo
 txt(28,y,str(budget),c,10,main)
 ci(X,y,-t['diff'],-t.hi,-t.lo,c,'D' if main else 'o')
txt(165,290,'MSE reduction vs. selected baseline (95% CI)',ink,8.7)
txt(307,177,'Six measured contrasts',ink,9.4,True,'left')
txt(307,201,fmt(r.gain_pct)+'% lower MSE',rust,12,True,'left')
txt(307,221,'Ridge  '+fmt(v.loc[6,'reference'],4)+'    P4  '+fmt(v.loc[6,'P4'],4),ink,9.2,False,'left')
txt(307,247,'Lower error in all five folds',ink,9.3,False,'left')
txt(307,261,'and in 81 of 113 elements',ink,9.3,False,'left')
save(5)
