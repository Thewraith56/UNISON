import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from sklearn.svm import SVC

circles=[((3,6),1.0),((7,7.5),0.8),((6.5,2.5),1.1)]
rects=[((1,1.5),(2,1.2)),((8,4),(1.2,2.2))]  # (lower-left),(w,h)
def inside(p):
    x,y=p
    for (cx,cy),r in circles:
        if (x-cx)**2+(y-cy)**2<=r*r: return True
    for (ax,ay),(w,h) in rects:
        if ax<=x<=ax+w and ay<=y<=ay+h: return True
    return False
def lidar(pos,L=90,dmax=3.5,step=0.02):
    pts,lab=[],[]
    for th in np.linspace(0,2*np.pi,L,endpoint=False):
        d=dir=np.array([np.cos(th),np.sin(th)]); hit=None
        for s in np.arange(0,dmax,step):
            q=pos+s*dir
            if inside(q): hit=q;break
        if hit is not None: pts.append(hit);lab.append(+1)
        else: pts.append(pos+dmax*dir);lab.append(-1)
    return np.array(pts),np.array(lab)

def draw_world(ax):
    for (cx,cy),r in circles: ax.add_patch(Circle((cx,cy),r,color="0.75",zorder=0))
    for (a,b),(w,h) in rects: ax.add_patch(Rectangle((a,b),w,h,color="0.75",zorder=0))
    ax.set_xlim(-0.5,10.5);ax.set_ylim(-0.5,10.5);ax.set_aspect("equal");ax.set_xticks([]);ax.set_yticks([])

xx,yy=np.meshgrid(np.linspace(-0.5,10.5,300),np.linspace(-0.5,10.5,300))
G=np.c_[xx.ravel(),yy.ravel()]
def fit_plot(ax,robots,gamma,title,show_pts=True):
    P,Y=[],[]
    for r in robots:
        p,y=lidar(np.array(r));P.append(p);Y.append(y)
    P=np.vstack(P);Y=np.concatenate(Y)
    clf=SVC(kernel="rbf",gamma=gamma,C=1e3).fit(P,Y)
    h=-clf.decision_function(G).reshape(xx.shape)  # flip so free = positive
    draw_world(ax)
    ax.contourf(xx,yy,h,levels=[-1e9,0],colors=["#e4572e"],alpha=0.30)
    ax.contour(xx,yy,h,levels=[0],colors=["#c0392b"],linewidths=2)
    if show_pts:
        ax.scatter(P[Y==1,0],P[Y==1,1],s=7,c="k",label="hit (+1)")
        ax.scatter(P[Y==-1,0],P[Y==-1,1],s=7,c="#2e86de",label="no hit (−1)")
    for r in robots: ax.plot(*r,"g*",ms=14,mec="k")
    ax.set_title(title,fontsize=11)

# Figure 1: one robot vs many robots
robots1=[(4.5,4.5)]
robots4=[(4.5,4.5),(1.5,8.5),(9.5,9.5),(9.5,1),(4,0.3)]
fig,axs=plt.subplots(1,3,figsize=(15,5.8))
ax=axs[0];draw_world(ax)
p,y=lidar(np.array(robots1[0]))
for q,l in zip(p,y): ax.plot([4.5,q[0]],[4.5,q[1]],c="k" if l==1 else "#2e86de",lw=0.4,alpha=0.6)
ax.plot(4.5,4.5,"g*",ms=14,mec="k");ax.set_title("(a) True world + one robot's laser beams\n(black = hit obstacle, blue = reached max range)",fontsize=11)
fit_plot(axs[1],robots1,0.6,"(b) SVM from ONE robot's scan\n(red region = 'unsafe' according to SVM)")
fit_plot(axs[2],robots4,0.6,"(c) SVM from FIVE robots' pooled scans")
axs[1].legend(loc="lower right",fontsize=8)
plt.tight_layout(rect=[0,0,1,0.95]);plt.savefig("svm_obstacles.png",dpi=130)

# Figure 2: gamma effect
fig,axs=plt.subplots(1,3,figsize=(15,5.8))
for ax,g,t in zip(axs,[0.03,0.6,20],["γ too small (0.03): bumps too wide\n→ blobby, misses shapes","γ about right (0.6)","γ too large (20): bumps too narrow\n→ tiny islands around each point"]):
    fit_plot(ax,robots4,g,t)
plt.tight_layout(rect=[0,0,1,0.95]);plt.savefig("svm_gamma.png",dpi=130)
