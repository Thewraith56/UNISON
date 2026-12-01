exec(open("sim.py").read().split("# Figure 1")[0])
def lidar2(pos,L=90,dmax=3.5,step=0.02,n_free=4):
    P,Y=lidar(pos,L,dmax,step)
    extra=[]
    for q in P:
        for f in np.linspace(0.2,0.85,n_free): extra.append(pos+f*(q-pos))
    return np.vstack([P,extra]),np.concatenate([Y,-np.ones(len(extra))])
def fit2(ax,robots,gamma,title,along):
    P,Y=[],[]
    for r in robots:
        p,y=(lidar2 if along else lidar)(np.array(r));P.append(p);Y.append(y)
    P=np.vstack(P);Y=np.concatenate(Y)
    clf=SVC(kernel="rbf",gamma=gamma,C=1e3).fit(P,Y)
    h=-clf.decision_function(G).reshape(xx.shape)
    draw_world(ax)
    ax.contourf(xx,yy,h,levels=[-1e9,0],colors=["#e4572e"],alpha=0.30)
    ax.contour(xx,yy,h,levels=[0],colors=["#c0392b"],linewidths=2)
    ax.scatter(P[Y==1,0],P[Y==1,1],s=6,c="k")
    ax.scatter(P[Y==-1,0],P[Y==-1,1],s=4,c="#2e86de")
    for r in robots: ax.plot(*r,"g*",ms=14,mec="k")
    ax.set_title(title,fontsize=11)
robots4=[(4.5,4.5),(1.5,8.5),(9.5,9.5),(9.5,1),(4,0.3)]
fig,axs=plt.subplots(1,2,figsize=(11,5.8))
fit2(axs[0],[(4.5,4.5)],1.0,"ONE robot, + free points along each beam",True)
fit2(axs[1],robots4,1.0,"FIVE robots pooled, + free points along beams",True)
plt.tight_layout(rect=[0,0,1,0.97]);plt.savefig("svm_alongbeam.png",dpi=130)
