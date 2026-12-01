import sim, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
def world(ax):
    for cx,cy,r in sim.CIRC: ax.add_patch(Circle((cx,cy),r,color="0.7",zorder=0))
    for x0,y0,x1,y1 in sim.RECT: ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,color="0.7",zorder=0))
    ax.set_xlim(-0.5,10.5); ax.set_ylim(-0.5,10.5); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
cols=plt.cm.tab10(np.arange(6))
fig,axs=plt.subplots(1,3,figsize=(18,6.3))
for ax,meth,title in [(axs[0],"bayes","Proposed: Bayesian feature-map CBF"),(axs[1],"svm","Paper-style: SVM re-trained every step")]:
    r=sim.run(meth); world(ax); T=r["traj"]
    for i in range(6):
        ax.plot(T[:,i,0],T[:,i,1],c=cols[i],lw=2); ax.plot(*r["S"][i],"o",c=cols[i],ms=8); ax.plot(*r["G"][i],"*",c=cols[i],ms=15,mec="k")
        ax.plot(*T[-1,i],"s",c=cols[i],ms=7,mec="k")
    ax.set_title(f"{title}\nreached goal: {int(round(r['success']*6))}/6 | min obstacle clearance {r['min_obstacle_clearance']:.2f} m",fontsize=11)
    if meth=="bayes": M=r["maps"][0]
ax=axs[2]; world(ax)
xs=np.linspace(-0.5,10.5,140); X,Y=np.meshgrid(xs,xs); Q=np.c_[X.ravel(),Y.ravel()]
hv=np.concatenate([M.h_batch(Q[k:k+2000],2.0) for k in range(0,len(Q),2000)]).reshape(X.shape)
mu=np.concatenate([-M.h_batch(Q[k:k+2000],0.0) for k in range(0,len(Q),2000)]).reshape(X.shape)
im=ax.contourf(X,Y,np.clip(hv,-2,1.2),levels=20,cmap="RdYlGn",alpha=0.85)
ax.contour(X,Y,hv,levels=[0],colors="k",linewidths=2)
ax.contour(X,Y,-mu,levels=[0],colors="b",linewidths=1,linestyles="--")
ax.set_title("Agent 1's map at the end (shared scans + memory)\ncolour = h = -(mu + 2 sigma); black: h=0 used by CBF; blue dashed: mean only",fontsize=11)
plt.colorbar(im,ax=ax,fraction=0.046)
plt.tight_layout(); plt.savefig("closed_loop.png",dpi=105)
