"""Trajectory and map figures from the .npz files written by run_traj.py / map_snapshot.py.
Usage: python scripts/figures/traj_figs.py fig1|fig4|fig6b
   fig1  = UNISON on env 0 task 4 (run_traj.py unison 0 4 0)
   fig4  = map fields (map_snapshot.py 0 4 60 4)
   fig6b = with/without sub-goal layer (run_traj.py unison 3 1 0, run_traj.py unison_noplan 3 1 0)
"""
import numpy as np, matplotlib, sys
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.colors import TwoSlopeNorm
plt.rcParams.update({'font.family':'serif','font.size':9,'pdf.fonttype':42})
PAL=['#257de0','#f47230','#00b894','#f2a600','#ee7fac','#008a17','#6a4ce2','#ec4647']
from unison.paths import ROOT
FIG = ROOT / 'results' / 'figures'; R = str(FIG / 'data') + '/'; OUT = str(FIG) + '/'
def obstacles(ax,d,fc='#cfcfcf'):
    for x0,y0,x1,y1 in d['rects']: ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fc=fc,ec='#555555',lw=0.6,zorder=1))
    for cx,cy,rr in d['circles']: ax.add_patch(Circle((cx,cy),rr,fc=fc,ec='#555555',lw=0.6,zorder=1))
def panel(ax,f,title):
    d=np.load(R+f); P=d['P']; act=d['active']; st=d['status']
    obstacles(ax,d)
    for i in range(P.shape[1]):
        n=int(min(len(P)-1,d['steps'][i])); c=PAL[i]
        ax.plot(P[:n+1,i,0],P[:n+1,i,1],color=c,lw=1.1,zorder=2)
        ax.plot(*d['S'][i],'o',ms=4,mfc='white',mec=c,mew=1.1,zorder=3)
        ax.plot(*d['G'][i],'*',ms=6,color=c,zorder=3)
        end=P[n,i]
        if st[i]==2: ax.plot(*end,'X',ms=8,color='#c00000',mec='black',mew=0.6,zorder=5)
        elif st[i]==0: ax.plot(*end,'s',ms=6,mfc='none',mec='black',mew=1.2,zorder=5)
    nc=int((st==2).sum()); nt=int((st==0).sum())
    ax.set_title(f'{title}\n{int((st==1).sum())}/8 reached, {nc} collided, {nt} timed out',fontsize=8.5)
    ax.set_xlim(0,8); ax.set_ylim(0,6); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color('#888888')
def legend(fig,y=0.0):
    from matplotlib.lines import Line2D
    h=[Line2D([],[],marker='o',ls='',mfc='white',mec='#444',label='start'),Line2D([],[],marker='*',ls='',color='#444',ms=7,label='goal'),
       Line2D([],[],marker='X',ls='',color='#c00000',mec='black',ms=8,label='collision'),Line2D([],[],marker='s',ls='',mfc='none',mec='black',ms=6,label='timed out (1000 steps)')]
    fig.legend(handles=h,loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(0.5,y),fontsize=8)
which=sys.argv[1]
if which=='fig1':
    fig,ax=plt.subplots(1,1,figsize=(3.3,2.9))
    panel(ax,'unison_0_4_0.npz','UNISON, environment 0, task 4')
    from matplotlib.lines import Line2D
    h=[Line2D([],[],marker='o',ls='',mfc='white',mec='#444',label='start'),Line2D([],[],marker='*',ls='',color='#444',ms=7,label='goal')]
    fig.legend(handles=h,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(0.5,-0.01),fontsize=8); fig.tight_layout(rect=(0,0.07,1,1)); fig.savefig(OUT+'fig1_teaser.pdf',bbox_inches='tight')
if which=='fig6b':
    fig,axs=plt.subplots(1,2,figsize=(6.6,2.85))
    panel(axs[0],'unison_3_1_0.npz','With sub-goal layer'); panel(axs[1],'unison_noplan_3_1_0.npz','Without sub-goal layer')
    legend(fig,-0.02); fig.tight_layout(rect=(0,0.07,1,1)); fig.savefig(OUT+'fig6b_deadlock_layer.pdf',bbox_inches='tight')
if which=='fig4':
    d=np.load(R+'snap_0_4_60_4.npz'); X,Y=d['X'],d['Y']; b=float(d['beta']); i=int(d['i']); P=d['P']
    h=-(d['mu']+b*d['sig'])
    fig,axs=plt.subplots(1,4,figsize=(7.4,1.75)); axs=axs.reshape(2,2)
    def deco(ax,t):
        obstacles(ax,d,fc='none'); ax.set_xlim(0,8); ax.set_ylim(0,6); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t,fontsize=6.8)
        ax.plot(P[:,0],P[:,1],'o',ms=2.2,mfc='white',mec='black',mew=0.5,zorder=6)
        ax.plot(*P[i],'o',ms=4,mfc='#f2a600',mec='black',mew=0.6,zorder=7)
    def cbar(im,ax,lab):
        cb=fig.colorbar(im,ax=ax,fraction=0.046,pad=0.02,orientation='horizontal'); cb.ax.tick_params(labelsize=5.5)
    v=max(abs(d['hsvm']).max(),1e-6); vs=min(v,3)
    im=axs[0,0].pcolormesh(X,Y,np.clip(d['hsvm'],-vs,vs),cmap='RdBu',norm=TwoSlopeNorm(0,-vs,vs),shading='auto',rasterized=True)
    axs[0,0].contour(X,Y,d['hsvm'],levels=[0],colors='black',linewidths=0.9); deco(axs[0,0],'(a) SVM: $h_{\\mathrm{SVM}}$'); cbar(im,axs[0,0],'$h$ (blue = safe)')
    axs[0,0].plot(d['hits'][:,0],d['hits'][:,1],'.',ms=1.2,color='#333333',zorder=4)
    im=axs[0,1].pcolormesh(X,Y,np.clip(d['mu'],-1.2,1.2),cmap='RdBu_r',norm=TwoSlopeNorm(0,-1.2,1.2),shading='auto',rasterized=True)
    deco(axs[0,1],'(b) UNISON: mean $\\mu$'); cbar(im,axs[0,1],'$\\mu$')
    im=axs[1,0].pcolormesh(X,Y,d['sig'],cmap='Greys',shading='auto',rasterized=True,vmin=0)
    deco(axs[1,0],'(c) UNISON: $\\sigma$'); cbar(im,axs[1,0],'$\\sigma$')
    im=axs[1,1].pcolormesh(X,Y,np.clip(h,-3.6,3.6),cmap='RdBu',norm=TwoSlopeNorm(0,-3.6,3.6),shading='auto',rasterized=True)
    axs[1,1].contour(X,Y,h,levels=[0],colors='black',linewidths=0.9); deco(axs[1,1],'(d) UNISON: $h=-(\\mu+2\\sigma)$'); cbar(im,axs[1,1],'$h$ (blue = safe)')
    fig.subplots_adjust(wspace=0.06); fig.savefig(OUT+'fig4_map_fields.pdf',bbox_inches='tight',dpi=200)
