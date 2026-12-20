"""Fig. 6 (external model) and its supplementary version (all three models): referral rate by lesion profile.
Values: fig6_lesion_profile.csv from build_values.py (site, profile, model, estimate, 95% interval).
Profiles absent for a site have < 20 images.
  python figures/print/make_fig_lesion_profile.py <values dir>/fig6_lesion_profile.csv <out>/fig7_lesion_profile_audit.pdf <out>/fig_lesion_profile_retraining.pdf
"""
import csv,sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],'font.size':8,'pdf.fonttype':42,'axes.linewidth':.7})
INK,MUTED,GRID='#2b2b29','#5f5e58','#e6e5e0'
GROUPS=[('Non-referable',[('No DR lesion',)*2,('MA only',)*2]),
 ('Referable, no MA',[('Haemorrhage only',)*2,('Exudate only',)*2,('Cotton-wool spot only',)*2]),
 ('Referable, with MA',[('MA + haemorrhage only','MA + haemorrhage'),('MA + exudate or CWS',)*2]),
 ('Referable, other',[('>=2 referable lesion types','\u22652 referable types'),('PDR signs',)*2])]
SITES=['NMC','Retinal-Lesions']
M3=[('external','External model','#5b5a55','o'),('last_layer','Last-layer retraining','#2a78d6','s'),('full_fine_tuning','Full fine-tuning','#d9541e','D')]
def draw(v,path,models,step,height,values):
    fig,axes=plt.subplots(1,2,figsize=(5.42,height),sharey=True)
    fig.subplots_adjust(left=.262,right=.995,top=.93,bottom=.125 if values else .145,wspace=.06)
    y=0; pos=[]; heads=[]
    for g,rs in GROUPS:
        heads.append((y,g)); y+=.85
        for k,lab in rs: pos.append((y,k,lab)); y+=step
        y+=.25
    for ax,s in zip(axes,SITES):
        for yy,k,_ in pos:
            if (s,k,'external') not in v:
                ax.text(.02,yy,'fewer than 20 images',va='center',fontsize=7,color=MUTED,style='italic'); continue
            for j,(m,_,c,mk) in enumerate(models):
                e,lo,hi=v[s,k,m]; q=yy+(j-(len(models)-1)/2)*.36
                if len(models)==1: c='#5b5a55' if k in('No DR lesion','MA only') else '#2a78d6'
                ax.plot([lo,hi],[q,q],color=c,lw=1.6,solid_capstyle='butt',zorder=2)
                ax.plot(e,q,mk,ms=5.4 if len(models)==1 else 4.2,color=c,mec='white',mew=.7,zorder=3)
            if values: ax.text(1.19,yy,f'{v[s,k,"external"][0]:.2f}',va='center',ha='right',fontsize=8,color=INK)
        for yy,_ in heads[1:]: ax.axhline(yy-.55,color='#c9c8c0',lw=.7)
        ax.set_xlim(0,1.2 if values else 1.02); ax.set_xticks([0,.2,.4,.6,.8,1]); ax.set_xticklabels(['0','0.2','0.4','0.6','0.8','1'])
        ax.xaxis.grid(True,color=GRID,lw=.6); ax.set_axisbelow(True); ax.set_title(s,fontsize=9,loc='left',pad=4)
        ax.spines[['top','right']].set_visible(False); ax.tick_params(axis='y',length=0); ax.tick_params(axis='x',width=.7,length=3)
        ax.set_xlabel('Referral rate at specificity 0.825',fontsize=8)
    axes[0].set_ylim(y-.25-step/2+.0,-.5); axes[0].set_yticks([p[0] for p in pos]); axes[0].set_yticklabels([p[2] for p in pos])
    t=axes[0].get_yaxis_transform()
    for yy,g in heads: axes[0].text(-.025,yy,g,transform=t,fontsize=8,fontweight='bold',color=INK,va='center',ha='right',clip_on=False)
    if len(models)>1:
        fig.legend([Line2D([],[],color=c,marker=mk,ms=4.5,lw=1.6,mec='white',mew=.7) for _,_,c,mk in models],[m[1] for m in models],loc='lower center',bbox_to_anchor=(.6,-.005),ncol=3,frameon=False,fontsize=8,columnspacing=1.6)
    fig.savefig(path)
if __name__=='__main__':
    v={(r['site'],r['profile'],r['model']):tuple(float(r[k]) for k in('estimate','lo','hi')) for r in csv.DictReader(open(sys.argv[1]))}
    draw(v,sys.argv[2],M3[:1],1.0,3.45,True)
    draw(v,sys.argv[3],M3,1.35,4.6,False)
