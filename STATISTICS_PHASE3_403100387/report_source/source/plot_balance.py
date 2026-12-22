from pathlib import Path
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
data=Path(sys.argv[1])
out=Path(sys.argv[2])
out.mkdir(parents=True,exist_ok=True)
a=pd.read_csv(data/'balance.csv')
names={'age':'Age (scaled)','age2':'Age squared','female':'Female','employed':'Employed','job_unknown':'Job status unknown','household':'Household size','foreign':'Born outside US','race_1':'Race/ethnicity code 1','race_2':'Race/ethnicity code 2','race_3':'Race/ethnicity code 3','race_4':'Race/ethnicity code 4','race_6':'Race/ethnicity code 6','race_7':'Race/ethnicity code 7','sleep':'Valid sleep times','D0':'D (missing set to 0)','M0':'M (missing set to 0)','D_available':'D (available)','M_available':'M (available)','Y':'PHQ-9','A':'PHQ-9 ≥ 10'}
fig,axs=plt.subplots(1,2,figsize=(11.3,6.4),sharex=True)
for i,ax in enumerate(axs,1):
 b=a[(a.stage==i)&a.smd_before.notna()&a.smd_after.notna()].copy()
 b['before']=b.smd_before.abs(); b['after']=b.smd_after.abs()
 b=b.sort_values(['before','feature'],ascending=[True,True]).reset_index(drop=True)
 yy=np.arange(len(b))
 for j,r in b.iterrows():
  ax.plot([r.before,r.after],[j,j],color='#aab1a1',lw=1.3,zorder=1)
 ax.scatter(b.before,yy,facecolors='white',edgecolors='#954c2c',s=36,label='Before',zorder=2)
 ax.scatter(b.after,yy,color='#515d37',marker='D',s=21,label='After',zorder=3)
 lost=b.lost_category.astype(bool).to_numpy()
 ax.scatter(b.loc[lost,'after'],yy[lost],s=100,facecolors='none',edgecolors='#954c2c',linewidth=1.5,zorder=4)
 ax.set_yticks(yy,[names[k]+(' *' if l else '') for k,l in zip(b.feature,lost)],fontsize=9)
 ax.set_title('Stage '+str(i)+(' · Valid PHQ-9' if i==1 else ' · Valid sleep'),loc='left',fontweight='bold',fontsize=11)
 ax.set_xlim(-.003,.066)
 ax.grid(axis='x',alpha=.25)
 ax.set_xlabel('Absolute standardized mean difference',fontsize=9)
 ax.spines[['top','right','left']].set_visible(False)
 ax.tick_params(axis='y',length=0)
 ax.tick_params(axis='x',labelsize=8)
handles,labels=axs[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.55,.99),ncol=2,frameon=False)
fig.subplots_adjust(top=.89,bottom=.11,left=.18,right=.99,wspace=.74)
fig.savefig(out/'balance_paired.png',dpi=180,facecolor='white',bbox_inches='tight')
plt.close(fig)
