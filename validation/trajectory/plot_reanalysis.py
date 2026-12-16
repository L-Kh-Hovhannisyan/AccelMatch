import argparse
from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ap=argparse.ArgumentParser(); ap.add_argument('--results',default='reanalysis.csv'); ap.add_argument('--out',default='figures/trajectory_ablation.pdf');args=ap.parse_args()
d=pd.read_csv(args.results); keys=['source','type']; a=d[d.method=='Adaptive'].set_index(keys); l=d[d.method=='Local239_31'].set_index(keys); b=d[d.method=='Adaptive_PGD2'].set_index(keys)
assert len(l)==len(a)==len(b)==64
oracle=l.scalar_feasible; passed=a.refined_pass
counts=[int((oracle&passed).sum()),int((~oracle&passed).sum()),int((oracle&~passed).sum()),int((~oracle&~passed).sum())]
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9})
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(7.5,3.6),gridspec_kw={'width_ratios':[1.06,1]})
labels=['Both pass','Adaptive only','Oracle only','Neither passes']; colors=['#5078a1','#2c7f80','#a5a5a5','#d3d3d3']; y=np.arange(4)
bars=ax1.barh(y,counts,color=colors,height=.61); ax1.set_yticks(y,labels);ax1.invert_yaxis();ax1.set_xlim(0,43);ax1.set_xticks([0,10,20,30,40]);ax1.set_xlabel('Paired conditions'); ax1.set_title('(a) Scalar oracle vs Adaptive',loc='left',pad=11,fontsize=10)
ax1.bar_label(bars,padding=3,fontsize=9);ax1.xaxis.grid(alpha=.2);ax1.set_axisbelow(True)
x=np.arange(3); w=.34
upper=[int(t.refined_joint.sum()) for t in (l,a,b)];two=[int(t.two_sided.sum()) for t in (l,a,b)]
ax2.bar(x-w/2,upper,w,label=r'$R_d\leq2$',color='#8da9c2');ax2.bar(x+w/2,two,w,label=r'$0.5\leq R_d\leq2$',color='#305e88');ax2.set_xticks(x,['Local','Adaptive','Adaptive\n+ PGD']);ax2.set_ylim(0,64);ax2.set_yticks([0,16,32,48,64]);ax2.set_ylabel('Joint passes out of 64');ax2.set_title('(b) Displacement sensitivity',loc='left',pad=11,fontsize=10);ax2.yaxis.grid(alpha=.2);ax2.set_axisbelow(True)
for cont in ax2.containers:ax2.bar_label(cont,padding=2,fontsize=8)
ax2.legend(loc='upper center',bbox_to_anchor=(.5,-.20),ncol=2,frameon=False,fontsize=9,columnspacing=1.1,handlelength=1.4)
fig.subplots_adjust(left=.19,right=.98,bottom=.24,top=.88,wspace=.42);fig.savefig(args.out,bbox_inches='tight',pad_inches=.12)
print(counts,upper,two)
