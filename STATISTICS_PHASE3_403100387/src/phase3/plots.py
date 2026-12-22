"""Aggregate figures. No subject labels or individual residual exports."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

INK,TEAL,GOLD,SKY = '#18344f','#00786e','#b35422','#537dab'
COLORS = (INK,TEAL,GOLD,SKY)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#a2b3bf','text.color':INK,'axes.labelcolor':INK,
                     'xtick.color':INK,'ytick.color':INK,'axes.titleweight':'bold',
                     'axes.titlelocation':'left','axes.titlepad':9,'axes.titlesize':11,
                     'axes.grid':True,'axes.axisbelow':True,'grid.alpha':.22})


def figures(d,out):
    dst = out/'figures'
    dst.mkdir(exist_ok=True)
    def read(k):
        return pd.read_csv(out/(k+'.csv'))
    def finish(fig,name):
        fig.tight_layout(pad=1.05)
        fig.savefig(dst/(name+'.png'),dpi=200,facecolor='white')
        plt.close(fig)
    def forest(ax,rows,labels,title,unit,zero=False):
        for i,(_,r) in enumerate(rows.iterrows()):
            y = len(rows)-1-i
            ax.errorbar(r.estimate,y,xerr=[[r.estimate-r.lo],[r.hi-r.estimate]],fmt='o',
                        capsize=5,color=COLORS[(i+1)%4],lw=2.2,ms=7)
        if zero:
            ax.axvline(0,color=INK,lw=1,ls='--')
        ax.set(yticks=np.arange(len(rows)),yticklabels=labels[::-1],ylim=(-.65,len(rows)-.35),
               title=title,xlabel=unit)
        ax.margins(x=.08)
        ax.grid(axis='y',visible=False)
    t = read('estimates').set_index('parameter')
    fig,ax = plt.subplots(figsize=(8,2.4))
    forest(ax,t.loc[['dM','dD']],['Midpoint  M','Duration  D'],
           'Weighted differences   |   marginal 95% intervals','PHQ-9 points   (at least 1 h minus under 1 h)',True)
    finish(fig,'main')
    fig,axes = plt.subplots(1,2,figsize=(9,2.7))
    for ax,k,title,unit in zip(axes,['std','pp'],['Common-SD scale','Screening difference'],
                               ['Overall weighted SD units','Percentage points']):
        forest(ax,t.loc[[k+'M',k+'D']],['M','D'],title,unit,True)
    finish(fig,'effects')
    b = read('mec_draws')
    fig,axes = plt.subplots(1,2,figsize=(9.4,3.2))
    for ax,k,title,unit in zip(axes,['dr','dR2'],['Difference in correlations','Difference in simple R²'],
                               ['r(M) − r(D)','R²(M) − R²(D)']):
        ax.hist(b[k],bins=38,color=TEAL,alpha=.84,ec='white',lw=.35)
        ax.axvline(0,color=INK,lw=1.25,ls='--')
        ax.axvline(t.loc[k,'estimate'],color=GOLD,lw=2)
        ax.set(title=title,xlabel=unit,ylabel='Replicates')
        ax.locator_params(axis='x',nbins=5)
    finish(fig,'bootstrap')
    fig,axes = plt.subplots(1,2,figsize=(9.5,3.2),gridspec_kw={'width_ratios':[1,1.3]})
    g = read('groups')
    forest(axes[0],g,['00','10','01','11'],'Group means','PHQ-9 points')
    if (out/'pairwise.csv').is_file():
        pairs = read('pairwise')
        forest(axes[1],pairs,[s.replace('G','') for s in pairs.contrast],
               'Pair differences','PHQ-9 points',True)
    else:
        axes[1].axis('off')
    finish(fig,'groups')
    fig,axes = plt.subplots(1,3,figsize=(10.5,3.45))
    samples = [d.Y[d.main & (d.group==i)].to_numpy() for i in range(4)]
    labels = ['00','10','01','11']
    residuals = [x-x.mean() for x in samples]
    for k,x in enumerate(samples):
        axes[0].step(np.arange(28),np.bincount(x.astype(int),minlength=28)*100/len(x),
                     color=COLORS[k],label=labels[k],where='mid')
    axes[0].legend(frameon=False,ncol=2,fontsize=8)
    axes[0].set(xlabel='PHQ-9 points',ylabel='Within group (%)',title='Raw distributions')
    bp = axes[1].boxplot(residuals,tick_labels=labels,patch_artist=True,showfliers=False,
                         medianprops={'color':'white','linewidth':2})
    for box,color in zip(bp['boxes'],COLORS):
        box.set_facecolor(color)
    axes[1].set(xlabel='Group (B,C)',ylabel='Residual (points)',title='Centered by group')
    res = np.concatenate(residuals)
    q = np.linspace(.001,.999,250)
    z = stats.norm.ppf(q)*res.std()
    axes[2].plot(z,z,'--',color=GOLD)
    axes[2].plot(z,np.quantile(res,q),color=TEAL,lw=2)
    axes[2].set(xlabel='Normal quantile (points)',ylabel='Residual quantile (points)',title='Residual Q–Q')
    finish(fig,'diagnostics')
    detail,sim = read('srs_draws'),read('srs')
    fig,axes = plt.subplots(2,2,figsize=(9.6,5.1))
    for ax,k,title in zip(axes.flat,['mu','pA','dM','dD'],
                          ['Mean score (points)','Screening proportion','M contrast (points)','D contrast (points)']):
        edges = np.linspace(detail[k].min(),detail[k].max(),59)
        for (n,f),color in zip(detail.groupby('n'),COLORS):
            ax.hist(f[k],density=True,bins=edges,histtype='step',lw=1.65,color=color,label='n = '+str(n))
        ax.axvline(sim[sim.parameter==k].finite_population.iloc[0],ls='--',lw=1,color='#656565')
        ax.set(xlabel=title,ylabel='Density')
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.suptitle('SRS without replacement   |   5,000 draws per size',weight='bold',fontsize=12)
    finish(fig,'srs')
    bal = read('balance')
    fig,axes = plt.subplots(1,2,figsize=(9,2.8))
    for i,ax in enumerate(axes,1):
        sub = bal[bal.stage==i].dropna(subset=['smd_after'])
        for col,label,c in [('smd_before','Before',SKY),('smd_after','After',TEAL)]:
            v = np.sort(sub[col].abs().values)[::-1]
            ax.plot(np.arange(1,len(v)+1),v,'o-',color=c,label=label,lw=1.3,ms=4)
        ax.set(title='Stage '+str(i),xlabel='Feature rank within series',ylabel='Absolute SMD',ylim=(-.002,.066))
        ax.legend(frameon=False)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    finish(fig,'balance')
    s = read('sensitivity')
    fig,axes = plt.subplots(1,2,figsize=(9.4,2.9))
    for ax,k,label in zip(axes,'MD',['Midpoint','Duration']):
        q = s[(s.parameter=='d'+k)&s.case.isin(['ge0.5','ge1','gt1','ge2'])]
        forest(ax,q,['≥0.5','≥1','>1','≥2'],label+' threshold (h)','PHQ-9 difference (points)',True)
    finish(fig,'thresholds')
