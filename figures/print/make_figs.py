"""Main text Figs. 4, 5 and 7 and Supplementary Fig. 3 at the width they are printed (no scaling, text >= 7 pt).
Values: fig4.csv, fig5.csv, fig7.csv, fig7_crosstab.csv and supp_fig3.csv from build_values.py.

  python figures/print/make_figs.py <values dir> <out dir> [fig4 fig5 fig7 supp_fig3]   (default: every figure)
"""
import csv,os,sys
import matplotlib as mpl; mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle,Patch
VAL,OUT=sys.argv[1],sys.argv[2]; ONLY=sys.argv[3:]; want=lambda n:not ONLY or n in ONLY; os.makedirs(OUT,exist_ok=True); rd=lambda n:list(csv.DictReader(open(os.path.join(VAL,n+'.csv'),encoding='utf-8')))
def save(f,n): f.savefig(os.path.join(OUT,n+'.pdf')); plt.close(f)
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],'font.size':8,'axes.labelsize':8,'axes.titlesize':8.5,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':7.5,'legend.frameon':False,
 'pdf.fonttype':42,'axes.linewidth':.7,'xtick.major.width':.7,'ytick.major.width':.7,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True})
INK,MUT,GRID,GREY,BLUE,OR='#2b2b29','#5f5e58','#e6e5e0','#5b5a55','#2a78d6','#d9541e'; W=5.42
if want('fig4'):  # Fig. 4
    M=[('external','External model',GREY,'o'),('last_layer','Last-layer retraining',BLUE,'s'),('full_fine_tuning','Full fine-tuning',OR,'D')]
    S=['APTOS','Retinal-Lesions','DDR','NMC','NMC, pooled model']; v={(r['site'],r['model']):[float(r[k]) for k in('estimate','lo','hi')] for r in rd('fig4')}
    f,a=plt.subplots(figsize=(W,2.75)); f.subplots_adjust(left=.1,right=.995,top=.9,bottom=.17)
    for i,s in enumerate(S):
        for j,(m,_,c,k) in enumerate(M):
            e,lo,hi=v[s,m]; x=i+(j-1)*.22; a.plot([x,x],[lo,hi],color=c,lw=1.7,solid_capstyle='butt'); a.plot(x,e,k,ms=5.2,color=c,mec='white',mew=.7,zorder=3)
    a.axhline(.825,color='#333',lw=.9,ls=(0,(4,2.5)),zorder=1); a.text(.56,.833,'target 0.825',fontsize=7.5,color=INK,va='bottom'); a.axvline(.5,color='#c9c8c0',lw=.8)
    a.set_xlim(-.45,4.45); a.set_ylim(.4,1); a.yaxis.grid(True,color=GRID,lw=.6); a.set_xticks(range(5)); a.set_xticklabels(['APTOS\n(control)','Retinal-Lesions','DDR*','NMC','NMC\n(pooled model)']); a.set_ylabel('Spec$_{85}$')
    f.legend([Line2D([],[],color=c,marker=k,ms=5,lw=1.7,mec='white',mew=.7) for _,_,c,k in M],[m[1] for m in M],loc='upper center',bbox_to_anchor=(.55,1.01),ncol=3); save(f,'fig4')
if want('fig5'):  # Fig. 5
    r5=rd('fig5'); g=lambda s:[r for r in r5 if r['series']==s]; N=lambda q,k:[float(r[k]) for r in q]; X=range(6)
    f,(a,b)=plt.subplots(1,2,figsize=(W,3.2)); f.subplots_adjust(left=.1,right=.995,top=.79,bottom=.135,wspace=.27)
    for s,l,c,lw,ms,ls,k in (('main','ResNet-50 (main)',INK,2,5,'-','o'),('seed43','ResNet-50 seed 43','#8a8a85',1.1,3.6,'-','v'),('seed44','ResNet-50 seed 44','#8a8a85',1.1,3.6,'--','^'),('vit','ViT-B/16',BLUE,1.2,3.8,'-','s'),('retfound','RETFound',OR,1.2,3.8,'-','D')):
        q=g(s); a.plot(X,N(q,'estimate'),color=c,lw=lw,ms=ms,ls=ls,marker=k,label=l,zorder=4 if s=='main' else 3)
        if s=='main': a.fill_between(X,N(q,'lo'),N(q,'hi'),color='#e3e2dc',lw=0,zorder=1)
    a.axhline(.5,color=MUT,lw=.8,ls=':'); a.text(5.1,.505,'chance',ha='right',va='bottom',fontsize=7.5,color=MUT); a.set_ylim(.4,1.03); a.set_ylabel('Balanced accuracy')
    for s,l,c,ls,k in (('nmc_ordering','NMC, ordering problem (6)',OR,'--','D'),('public_reachable','Public, reachable (6)',BLUE,'-','s'),('public_ordering','Public, ordering problem (5)',OR,'-','o')):
        q=g(s); b.plot(X,N(q,'estimate'),color=c,lw=1.6,ms=4.5,ls=ls,marker=k,label=l,zorder=3); b.fill_between(X,N(q,'lo'),N(q,'hi'),color=c,alpha=.15,lw=0)
    b.set_ylim(0,1.05); b.set_ylabel('Proportion of draws')
    for x,t in((a,'(a) Public sites pooled'),(b,'(b) Main configuration')):
        x.set_xticks(X); x.set_xticklabels(['5','10','20','50','100','half']); x.set_xlabel('Labelled images per grade'); x.yaxis.grid(True,color=GRID,lw=.6); x.set_title(t,loc='left',pad=38)
    a.legend(loc='lower left',bbox_to_anchor=(-.08,.985),ncol=2,handlelength=1.7,columnspacing=.7,handletextpad=.4,borderaxespad=0,labelspacing=.25,fontsize=7); b.legend(loc='lower left',bbox_to_anchor=(0,.985),handlelength=2.2,borderaxespad=0,labelspacing=.25,fontsize=7); save(f,'fig5')
if want('fig7'):  # Fig. 7
    T=[[int(r[f'E{j}']) for j in range(5)] for r in rd('fig7_crosstab')]
    f=plt.figure(figsize=(W,2.85)); a=f.add_axes([.075,.15,.385,.385*W/2.85]); b=f.add_axes([.625,.15,.37,.385*W/2.85])
    a.imshow(T,cmap='Blues',vmin=0,vmax=681)
    for i in range(5):
        for j in range(5): a.text(j,i,T[i][j],ha='center',va='center',fontsize=8,color='white' if T[i][j]>340 else INK)
        a.add_patch(Rectangle((i-.5,i-.5),1,1,fill=False,ec=INK,lw=1.1))
    a.spines[:].set_visible(False); a.set_xticks(range(5)); a.set_yticks(range(5)); a.tick_params(length=2); a.set_xlabel('EyePACS grade'); a.set_ylabel('Consensus grade'); a.set_title('(a) Grades of the same images',loc='left')
    for k,r in enumerate(rd('fig7')):
        e,lo,hi,q,w=[float(r[c]) for c in('estimate','lo','hi','band_lo','band_hi')]; b.add_patch(Rectangle((k-.24,q),.48,w-q,color='#dcdbd4',lw=0)); b.plot([k,k],[lo,hi],color=INK,lw=1.8); b.plot(k,e,'o',ms=6.5,color=INK,mec='white',mew=1)
    b.axhline(0,color=MUT,lw=.9); b.set_xlim(-.5,3.5); b.set_ylim(-1.02,.17); b.set_yticks([-.8,-.6,-.4,-.2,0]); b.yaxis.grid(True,color=GRID,lw=.6); b.set_xticks(range(4)); b.set_xticklabels(['0|1','1|2','2|3','3|4']); b.set_xlabel('Threshold (1|2 = referral)'); b.set_ylabel('EyePACS \u2212 consensus threshold'); b.set_title('(b) Threshold difference',loc='left'); save(f,'fig7')
if want('supp_fig3'):  # Supplementary Fig. 3
    R=rd('supp_fig3'); F=[]; [F.append(r['feature']) for r in R if r['feature'] not in F]
    f,(a,b)=plt.subplots(1,2,figsize=(W,4.7),sharey=True,gridspec_kw=dict(width_ratios=[1.12,1])); f.subplots_adjust(left=.265,right=.985,top=.885,bottom=.095,wspace=.07); yy=lambda i:i+.35*(i>3)+.35*(i>7)
    for s,ax,c,k,d in(('consensus',a,INK,'o',-.19),('eyepacs',a,'#d9548a','s',.19),('external',b,'#8a8a85','o',-.19),('single_source',b,INK,'s',.19)):
        for r in R:
            if r['series']!=s: continue
            e,lo,hi=[float(r[x]) for x in('estimate','lo','hi')]; y=yy(F.index(r['feature']))+d
            if ax is a and hi>4.7: ax.annotate('',xy=(4.75,y),xytext=(lo,y),arrowprops=dict(arrowstyle='->',color=c,lw=1.5,shrinkA=0,shrinkB=0,mutation_scale=8)); ax.text(4.85,y,f'{hi:.1f}',fontsize=7,va='center',color=c)
            else: ax.plot([lo,hi],[y,y],color=c,lw=1.5,solid_capstyle='butt')
            o=s=='single_source'; ax.plot(e,y,k,ms=4.6,color='white' if o else c,mec=c if o else 'white',mew=1 if o else .7,zorder=3)
    for ax in(a,b): ax.xaxis.grid(True,color=GRID,lw=.6); ax.axvline(0,color=MUT,lw=.9); ax.tick_params(axis='y',length=0); [ax.axhline(q,color='#c9c8c0',lw=.7) for q in(3.675,8.025)]
    a.set_ylim(yy(13)+.6,-.6); a.set_yticks([yy(i) for i in range(14)]); a.set_yticklabels(F); a.set_xlim(-1,5.5); a.set_xticks(range(-1,6)); b.set_xlim(-.4,.63); b.set_xticks([-.4,-.2,0,.2,.4,.6]); a.set_xlabel('Standardized coefficient'); b.set_xlabel('Change in score per SD')
    a.set_title('(a) Reader groups',loc='left',pad=18); b.set_title('(b) Model score',loc='left',pad=18); L=lambda c,k,o=0:Line2D([],[],color=c,marker=k,ms=4.6,lw=1.5,mfc='white' if o else c,mec=c if o else 'white')
    a.legend([L(INK,'o'),L('#d9548a','s')],['Consensus','EyePACS'],loc='lower left',bbox_to_anchor=(0,.99),ncol=2,borderaxespad=0,columnspacing=1,handletextpad=.4); b.legend([L('#8a8a85','o'),L(INK,'s',1)],['Multi-source','Single-source'],loc='lower left',bbox_to_anchor=(0,.99),ncol=2,borderaxespad=0,columnspacing=.8,handletextpad=.4,handlelength=1.6); save(f,'supp_fig3')
