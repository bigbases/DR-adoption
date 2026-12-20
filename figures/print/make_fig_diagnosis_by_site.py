"""Main text Fig. 2: Step 1 diagnosis by site (main configuration) and in the other configurations.
Values: fig2_diagnosis_by_site.csv from build_values.py (Spec85 [95% interval] and diagnosis on s and P(y>=2|x)).

  python figures/print/make_fig_diagnosis_by_site.py <values dir> <out dir>
"""
import csv, os, sys
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
mpl.rcParams['font.sans-serif']=['Arial','Liberation Sans','DejaVu Sans']
here=os.path.dirname(os.path.abspath(__file__)); VAL,OUT=sys.argv[1],sys.argv[2]
cfg=['s42','s43','s44','vit','ret']; rows=[]; V={}
for r in csv.DictReader(open(os.path.join(VAL,'fig2_diagnosis_by_site.csv'),encoding='utf-8')):
    if r['site'] not in rows: rows.append(r['site'])
    V[rows.index(r['site']),cfg.index(r['config']),r['score']=='P2']=(float(r['est']),float(r['lo']),float(r['hi']),r['diagnosis'],r['open']=='True')
# borderline: interval contains 0.825, or the two scores give different diagnoses
star=lambda i,j:V[i,j,False][4] or V[i,j,False][3]!=V[i,j,True][3] and 'met' not in (V[i,j,False][3],V[i,j,True][3])
mpl.rcParams.update({'font.family':'sans-serif','font.size':8,'pdf.fonttype':42})
INK='#2b2b29';MUT='#5b5a55';C={'met':'#5b5a55','thr':'#4176cf','ord':'#db7043'};T={'met':'#dcdbd6','thr':'#d3e0f5','ord':'#f8dccf'};N={'met':'Target met','thr':'Threshold','ord':'Ordering'}
lab=rows[:10]+['NMC without referable\nimages lacking MA']
Y=[];y=0
for i in range(11):
    if i in(6,8,10): y+=.35
    Y.append(y); y+=1
f,(a,b)=plt.subplots(1,2,figsize=(5.42,4.5),sharey=True,gridspec_kw={'width_ratios':[1.16,1],'wspace':.02})
a.axvspan(.4,.825,color='#efeeea',lw=0,zorder=0); a.axvline(.825,color='#333',ls=(0,(4,2)),lw=.9)
for i in range(11):
    e,lo,hi,d,o=V[i,0,False]; s=star(i,0)
    a.plot([lo,hi],[Y[i]]*2,color=C[d],lw=1.7,solid_capstyle='butt',zorder=2); a.plot(e,Y[i],'o',ms=5.8,mfc='white' if s else C[d],mec=C[d],mew=1.4,zorder=3)
    a.text(1.03,Y[i],f"{N[d]}{'*' if s else ''}",va='center',fontsize=7.5,color=INK)
    for j in range(1,5):
        x=j-1
        if (i,j,False) not in V: b.text(x+.5,Y[i],'–',ha='center',va='center',color=MUT); continue
        e,_,_,d,_=V[i,j,False]; b.add_patch(Rectangle((x+.03,Y[i]-.42),.94,.84,fc=T[d],ec=C[d] if d!=V[i,0,False][3] else 'none',lw=1.3))
        b.text(x+.5,Y[i],f"{e:.2f}{'*' if star(i,j) else ''}",ha='center',va='center',fontsize=7.5,color=INK)
f.subplots_adjust(left=.225,right=.998,top=.895,bottom=.145); a.set_xlim(.4,1.36); a.set_ylim(Y[-1]+.6,-.6); a.set_yticks(Y); a.set_yticklabels(lab,color=INK); a.set_xticks([.4,.6,.8,1.0])
for s in('top','right','left'): a.spines[s].set_visible(False)
a.spines['bottom'].set_bounds(.4,1.0); a.spines['bottom'].set_color('#999'); a.tick_params(axis='y',length=0); a.tick_params(axis='x',color='#999')
a.set_xlabel('Spec$_{85}$ with 95% interval',x=.31); a.set_title('(a) Main configuration',loc='left',fontsize=8.5,color=INK,pad=20)
a.text(.4,-.62,'not reachable',ha='left',va='bottom',fontsize=7,color=MUT); a.text(.825,-.62,'0.825',ha='center',va='bottom',fontsize=7,color=MUT)
b.set_xlim(0,4); b.axis('off'); b.set_title('(b) Spec$_{85}$, other configurations',loc='left',fontsize=8.5,color=INK,pad=20)
for x,t in enumerate(['Seed 43','Seed 44','ViT-B/16','RETFound']): b.text(x+.5,-.62,t,ha='center',va='bottom',fontsize=7,color=MUT)
h=[Line2D([],[],marker='o',ls='',ms=6,mfc=C[d],mec=C[d],label=l) for d,l in(('met','Target met'),('thr','Threshold'),('ord','Ordering'))]
h+=[Line2D([],[],marker='o',ls='',ms=6,mfc='white',mec=MUT,mew=1.4,label='Borderline*'),Rectangle((0,0),1,1,fc='white',ec=MUT,lw=1.3,label='Differs from main')]
f.legend(handles=h,loc='lower center',ncol=5,frameon=False,fontsize=7.5,bbox_to_anchor=(.5,-.005),handletextpad=.3,columnspacing=1.1)
os.makedirs(OUT,exist_ok=True); f.savefig(os.path.join(OUT,'fig_diagnosis_by_site.pdf'))
